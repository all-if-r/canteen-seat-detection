"""Streamlit web application for "Ada Yang Duduk?" — Canteen Seat Availability Detection."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detector import SeatDetector, load_app_config
from src.seat_logic import FrameSeatResult, VALID_METHODS, evaluate_frame_seats
from src.smoothing import TemporalSmoother
from src.visualize import draw_annotations, draw_detections
from src.zones import ZoneConfig, ZoneValidationError, load_zones, scale_zones, validate_zone_dict

SUPPORTED_IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
SUPPORTED_VIDEO_EXTS: tuple[str, ...] = (".mp4", ".avi", ".mov")
DARK_IMAGE_THRESHOLD: float = 40.0
ZONES_DIR: Path = ROOT / "configs" / "zones"


@st.cache_resource(show_spinner="Loading YOLO11 detector...")
def load_detector(weights: str, iou: float, imgsz: int) -> SeatDetector:
    """Load and cache the YOLO11 detector across Streamlit reruns."""
    return SeatDetector(weights=weights, iou=iou, imgsz=imgsz)


def is_very_dark(frame_bgr: np.ndarray, threshold: float = DARK_IMAGE_THRESHOLD) -> bool:
    """Return True if a BGR frame's mean grayscale luminance is below ``threshold``."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()) < threshold


def decode_uploaded_image(data: bytes) -> np.ndarray | None:
    """Decode raw image bytes into a BGR NumPy array, or return None on failure."""
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    try:
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def open_video_writer(out_path: Path, fps: float, frame_size: tuple[int, int]) -> tuple[cv2.VideoWriter, str]:
    """Create an MP4 VideoWriter trying H.264 first, then falling back to ``mp4v``."""
    safe_fps = fps if (fps > 0 and np.isfinite(fps)) else 25.0
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out_path), fourcc, safe_fps, frame_size)
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError("Could not initialize an MP4 video writer with any supported codec.")


def _list_zone_files() -> list[Path]:
    """List available zone JSON files in ``configs/zones/``."""
    if not ZONES_DIR.exists():
        return []
    return sorted(ZONES_DIR.glob("*.json"))


def _resolve_zones(
    selected_zone_path: Path | None,
    uploaded_zone_bytes: bytes | None,
    image_size: tuple[int, int],
) -> tuple[ZoneConfig | None, str | None]:
    """Load and scale zone configuration, returning ``(zones, error_message)``."""
    try:
        if uploaded_zone_bytes is not None:
            try:
                raw = json.loads(uploaded_zone_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ZoneValidationError(f"Invalid uploaded zone JSON: {exc}", field_name="json") from exc
            cfg = validate_zone_dict(raw, strict=False)
            return scale_zones(cfg, image_size), None

        if selected_zone_path is None:
            return None, "No zone file selected or found in configs/zones/."
        return load_zones(selected_zone_path, image_size=image_size, strict=False), None
    except ZoneValidationError as exc:
        field_hint = f" (field: `{exc.field_name}`)" if exc.field_name else ""
        return None, f"Invalid or missing zone file{field_hint}: {exc}"
    except Exception as exc:  # noqa: BLE001
        return None, f"Unexpected error loading zone file: {exc}"


def _build_summary_tables(seat_result: FrameSeatResult) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build display DataFrames for tables and benches."""
    table_rows = [
        {
            "Table": t.table_id,
            "Benches": ", ".join(t.bench_ids),
            "Free Seats": t.free,
            "Occupied": t.occupied,
            "Reserved": t.reserved,
            "Capacity": t.capacity,
            "Status": "Needs Cleaning" if t.needs_cleaning else t.status.capitalize(),
        }
        for t in seat_result.tables.values()
    ]
    bench_rows = [
        {
            "Bench": b.bench_id,
            "Free Seats": b.free,
            "Occupied": b.occupied,
            "Reserved": b.reserved,
            "Capacity": b.capacity,
            "Status": b.status.capitalize(),
        }
        for b in seat_result.benches.values()
    ]
    return pd.DataFrame(table_rows), pd.DataFrame(bench_rows)


def _render_results_panel(
    annotated_bgr: np.ndarray,
    seat_result: FrameSeatResult | None,
    fps: float,
    num_detections: int,
) -> None:
    """Display the annotated frame alongside seat-availability metrics and summary tables."""
    col_img, col_stats = st.columns([3, 2], gap="large")
    with col_img:
        st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    with col_stats:
        if seat_result is None:
            st.metric("Raw Detections", num_detections)
            st.metric("Speed (FPS)", f"{fps:.1f}")
            st.info("Showing raw detections because no valid zone file is loaded.")
            return

        m1, m2 = st.columns(2)
        m1.metric("Total Free Seats", f"{seat_result.total_free} / {seat_result.total_capacity}")
        m2.metric("Speed", f"{fps:.1f} FPS")

        m3, m4 = st.columns(2)
        m3.metric("Occupied", seat_result.total_occupied)
        m4.metric("Reserved", seat_result.total_reserved)

        cleaning_tables = [t.table_id for t in seat_result.tables.values() if t.needs_cleaning]
        if cleaning_tables:
            st.info(f"Tables needing cleaning: {', '.join(cleaning_tables)}")

        tables_df, benches_df = _build_summary_tables(seat_result)
        if not tables_df.empty:
            st.subheader("Free Seats per Table")
            st.dataframe(tables_df, use_container_width=True, hide_index=True)
        if not benches_df.empty:
            st.subheader("Per-Bench Breakdown")
            st.dataframe(benches_df, use_container_width=True, hide_index=True)


def process_single_frame(
    frame_bgr: np.ndarray,
    detector: SeatDetector,
    zones: ZoneConfig | None,
    zone_error: str | None,
    conf: float,
    method: str,
    cfg: dict[str, Any],
    show_boxes: bool = True,
) -> tuple[np.ndarray, FrameSeatResult | None, float, int, list[str]]:
    """Run detection, seat logic, and overlay rendering on a single BGR frame."""
    notes: list[str] = []
    if is_very_dark(frame_bgr):
        notes.append("warning:This image appears very dark — detection and seat results may be unreliable.")

    detections, ms = detector.predict(frame_bgr, conf=conf)
    fps = 1000.0 / ms if ms > 0 else 0.0

    if zone_error is not None or zones is None:
        if zone_error:
            notes.append(f"error:{zone_error} Showing raw object detections only.")
        annotated = draw_detections(frame_bgr, detections)
        return annotated, None, fps, len(detections), notes

    for warn in zones.warnings:
        notes.append(f"warning:{warn}")

    if not detections:
        notes.append("info:No people or belongings were detected in this frame; all benches are shown as free.")

    seat_res = evaluate_frame_seats(
        detections=detections,
        zones=zones,
        method=method,
        seat_width_cm=float(cfg["seat_width_cm"]),
        min_item_width_cm=float(cfg["min_item_width_cm"]),
        reservation_classes=cfg["reservation_classes"],
        cleaning_classes=cfg["cleaning_classes"],
    )
    annotated = draw_annotations(frame_bgr, detections, seat_res, zones, fps=fps, show_boxes=show_boxes)
    return annotated, seat_res, fps, len(detections), notes


def process_video_file(
    video_path: Path,
    out_video_path: Path,
    detector: SeatDetector,
    selected_zone_path: Path | None,
    uploaded_zone_bytes: bytes | None,
    conf: float,
    method: str,
    smoothing_seconds: float,
    cfg: dict[str, Any],
    show_boxes: bool = True,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Process an entire video file with temporal smoothing and write an annotated MP4."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video file. It may be corrupted or use an unsupported codec.")

    fps_in = float(cap.get(cv2.CAP_PROP_FPS))
    if fps_in <= 0 or not np.isfinite(fps_in):
        fps_in = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Video stream contains invalid frame dimensions.")

    zones, zone_error = _resolve_zones(selected_zone_path, uploaded_zone_bytes, (width, height))
    smoother = TemporalSmoother(smoothing_seconds=smoothing_seconds)
    writer, codec_used = open_video_writer(out_video_path, fps_in, (width, height))

    frame_idx = 0
    total_ms = 0.0
    dark_warned = False
    any_detections = False
    last_frame: np.ndarray | None = None
    last_seat_res: FrameSeatResult | None = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx == 0 and is_very_dark(frame):
                dark_warned = True

            detections, ms = detector.predict(frame, conf=conf)
            total_ms += ms
            if detections:
                any_detections = True
            inst_fps = 1000.0 / ms if ms > 0 else 0.0

            if zones is not None and zone_error is None:
                raw_res = evaluate_frame_seats(
                    detections=detections,
                    zones=zones,
                    method=method,
                    seat_width_cm=float(cfg["seat_width_cm"]),
                    min_item_width_cm=float(cfg["min_item_width_cm"]),
                    reservation_classes=cfg["reservation_classes"],
                    cleaning_classes=cfg["cleaning_classes"],
                )
                smoothed_res = smoother.update(raw_res, timestamp=frame_idx / fps_in)
                annotated = draw_annotations(
                    frame, detections, smoothed_res, zones, fps=inst_fps, show_boxes=show_boxes
                )
                last_seat_res = smoothed_res
            else:
                annotated = draw_detections(frame, detections)
                last_seat_res = None

            writer.write(annotated)
            last_frame = annotated
            frame_idx += 1

            if progress_callback is not None and total_frames > 0:
                progress_callback(min(1.0, frame_idx / total_frames), frame_idx, total_frames)
    finally:
        cap.release()
        writer.release()

    if frame_idx == 0:
        raise ValueError("No readable frames were found in the uploaded video.")

    avg_ms = total_ms / frame_idx
    return {
        "frames_processed": frame_idx,
        "avg_fps": (1000.0 / avg_ms) if avg_ms > 0 else 0.0,
        "codec": codec_used,
        "zones": zones,
        "zone_error": zone_error,
        "dark_warning": dark_warned,
        "any_detections": any_detections,
        "last_frame": last_frame,
        "last_seat_result": last_seat_res,
    }


def _emit_notes(notes: list[str]) -> None:
    """Render categorized status messages (error / warning / info) in Streamlit."""
    for entry in notes:
        kind, _, msg = entry.partition(":")
        if kind == "error":
            st.error(msg)
        elif kind == "warning":
            st.warning(msg)
        else:
            st.info(msg)


def _validate_upload_file(uploaded: Any, allowed_exts: tuple[str, ...], max_mb: float) -> str | None:
    """Validate uploaded file extension and size; return error message or None if valid."""
    ext = Path(uploaded.name).suffix.lower()
    if ext not in allowed_exts:
        return (
            f"Unsupported file type '{ext or '(none)'}'. "
            f"Supported types: {', '.join(allowed_exts)}."
        )
    max_bytes = int(max_mb * 1024 * 1024)
    if uploaded.size > max_bytes:
        size_mb = uploaded.size / (1024 * 1024)
        return f"File size ({size_mb:.1f} MB) exceeds the {max_mb:.0f} MB upload limit."
    return None


def main() -> None:
    """Streamlit application entry point."""
    st.set_page_config(
        page_title="Ada Yang Duduk? — Canteen Seat Detection",
        page_icon="🪑",
        layout="wide",
    )

    cfg = load_app_config(ROOT / "configs" / "app.yaml")
    max_upload_mb = float(cfg["max_upload_mb"])

    st.title("🪑 Ada Yang Duduk? — Canteen Seat Availability Detection")
    st.caption(
        "Detect free, occupied, and reserved seats on shared canteen benches, plus tables that need cleaning."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Configuration")

        zone_files = _list_zone_files()
        zone_options = [p.name for p in zone_files] + ["Upload custom zone JSON..."]
        default_zone_idx = zone_options.index("example_zone.json") if "example_zone.json" in zone_options else 0
        zone_choice = st.selectbox("Camera Zone File", options=zone_options, index=default_zone_idx)

        selected_zone_path: Path | None = None
        uploaded_zone_bytes: bytes | None = None
        if zone_choice == "Upload custom zone JSON...":
            z_upload = st.file_uploader("Upload Zone JSON", type=["json"])
            if z_upload is not None:
                uploaded_zone_bytes = z_upload.getvalue()
        elif zone_files:
            selected_zone_path = ZONES_DIR / zone_choice

        input_mode = st.radio(
            "Input Source",
            options=["Photo Upload", "Video Upload", "Webcam Snapshot", "Live Webcam (Local)"],
            index=0,
        )

        st.divider()
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.95,
            value=float(cfg["conf_threshold"]),
            step=0.05,
        )
        method = st.selectbox(
            "Seat-Counting Method",
            options=list(VALID_METHODS),
            index=list(VALID_METHODS).index(str(cfg["method"])) if str(cfg["method"]) in VALID_METHODS else 0,
        )
        smoothing_seconds = st.slider(
            "Temporal Smoothing (seconds)",
            min_value=0.0,
            max_value=10.0,
            value=float(cfg["smoothing_seconds"]),
            step=0.5,
            help="Status must persist for this duration before updating in video/webcam modes.",
        )
        show_boxes = st.checkbox("Show Detection Bounding Boxes", value=True)

    # Load model safely
    try:
        detector = load_detector(
            weights=str(cfg["weights"]),
            iou=float(cfg["iou_threshold"]),
            imgsz=int(cfg["imgsz"]),
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to initialize the YOLO11 detector: {exc}")
        return

    if detector.warning_message:
        st.warning(detector.warning_message)

    # --- Mode 1: Photo Upload ---
    if input_mode == "Photo Upload":
        uploaded = st.file_uploader(
            f"Upload a canteen photo ({', '.join(SUPPORTED_IMAGE_EXTS)}; max {max_upload_mb:.0f} MB)",
            type=None,  # Validate explicitly so unsupported types show a clear error per README 14
        )
        if uploaded is None:
            st.info("Upload a canteen photo from the same camera angle as the selected zone file to begin.")
            return

        err = _validate_upload_file(uploaded, SUPPORTED_IMAGE_EXTS, max_upload_mb)
        if err:
            st.error(err)
            return

        frame = decode_uploaded_image(uploaded.getvalue())
        if frame is None:
            st.error("Could not decode the uploaded image — the file appears corrupted or unreadable.")
            return

        h, w = frame.shape[:2]
        zones, zone_error = _resolve_zones(selected_zone_path, uploaded_zone_bytes, (w, h))
        with st.spinner("Running detection and seat availability analysis..."):
            annotated, seat_res, fps, n_dets, notes = process_single_frame(
                frame, detector, zones, zone_error, conf_threshold, method, cfg, show_boxes=show_boxes
            )
        _emit_notes(notes)
        _render_results_panel(annotated, seat_res, fps, n_dets)

    # --- Mode 2: Video Upload ---
    elif input_mode == "Video Upload":
        uploaded = st.file_uploader(
            f"Upload a canteen video ({', '.join(SUPPORTED_VIDEO_EXTS)}; max {max_upload_mb:.0f} MB)",
            type=None,
        )
        if uploaded is None:
            st.info("Upload a canteen video to run detection with temporal smoothing and download the overlay.")
            return

        err = _validate_upload_file(uploaded, SUPPORTED_VIDEO_EXTS, max_upload_mb)
        if err:
            st.error(err)
            return

        if st.button("Process Video", type="primary"):
            progress_bar = st.progress(0.0, text="Starting video processing...")
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp = Path(tmpdir)
                    in_path = tmp / f"input{Path(uploaded.name).suffix.lower()}"
                    out_path = tmp / "annotated_output.mp4"
                    in_path.write_bytes(uploaded.getvalue())

                    def _on_progress(frac: float, cur: int, tot: int) -> None:
                        progress_bar.progress(frac, text=f"Processing frame {cur} / {tot}...")

                    summary = process_video_file(
                        video_path=in_path,
                        out_video_path=out_path,
                        detector=detector,
                        selected_zone_path=selected_zone_path,
                        uploaded_zone_bytes=uploaded_zone_bytes,
                        conf=conf_threshold,
                        method=method,
                        smoothing_seconds=smoothing_seconds,
                        cfg=cfg,
                        show_boxes=show_boxes,
                        progress_callback=_on_progress,
                    )
                    video_bytes = out_path.read_bytes()
                progress_bar.progress(1.0, text=f"Done! Processed {summary['frames_processed']} frames.")

                if summary["zone_error"]:
                    st.error(f"{summary['zone_error']} Showing raw object detections only.")
                elif summary["zones"] is not None:
                    for warn in summary["zones"].warnings:
                        st.warning(warn)
                if summary["dark_warning"]:
                    st.warning("Video appears very dark — detection and seat results may be unreliable.")
                if not summary["any_detections"]:
                    st.info("No people or belongings were detected in the video; all benches are shown as free.")

                st.download_button(
                    label="Download Annotated Video (.mp4)",
                    data=video_bytes,
                    file_name=f"{Path(uploaded.name).stem}_annotated.mp4",
                    mime="video/mp4",
                )

                if summary["last_frame"] is not None:
                    st.subheader("Final Smoothed Frame & Summary")
                    _render_results_panel(
                        summary["last_frame"],
                        summary["last_seat_result"],
                        summary["avg_fps"],
                        num_detections=0,
                    )
            except ValueError as exc:
                progress_bar.empty()
                st.error(str(exc))
            except Exception as exc:  # noqa: BLE001
                progress_bar.empty()
                st.error(f"Could not process video: {exc}")

    # --- Mode 3: Webcam Snapshot ---
    elif input_mode == "Webcam Snapshot":
        snapshot = st.camera_input("Capture a snapshot from your camera")
        if snapshot is None:
            st.info("Allow browser camera access and take a photo, or switch to Photo/Video Upload.")
            return

        frame = decode_uploaded_image(snapshot.getvalue())
        if frame is None:
            st.error("Could not decode camera snapshot.")
            return

        h, w = frame.shape[:2]
        zones, zone_error = _resolve_zones(selected_zone_path, uploaded_zone_bytes, (w, h))
        annotated, seat_res, fps, n_dets, notes = process_single_frame(
            frame, detector, zones, zone_error, conf_threshold, method, cfg, show_boxes=show_boxes
        )
        _emit_notes(notes)
        _render_results_panel(annotated, seat_res, fps, n_dets)

    # --- Mode 4: Live Webcam (Local OpenCV) ---
    else:
        cam_idx = int(st.number_input("Camera Device Index", min_value=0, max_value=10, value=0, step=1))
        run_live = st.toggle("Start Live Webcam Stream", value=False)
        if not run_live:
            st.info("Toggle 'Start Live Webcam Stream' when running locally with a connected camera.")
            return

        cap = cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            cap.release()
            st.error(
                f"Webcam (index {cam_idx}) is not available. "
                "Please check camera connections/permissions or upload a photo/video instead."
            )
            return

        frame_placeholder = st.empty()
        stats_placeholder = st.empty()
        smoother = TemporalSmoother(smoothing_seconds=smoothing_seconds)
        t_start = time.monotonic()
        cached_zones: ZoneConfig | None = None
        cached_zone_err: str | None = None
        cached_size: tuple[int, int] | None = None

        try:
            while run_live:
                ok, frame = cap.read()
                if not ok or frame is None:
                    st.error("Lost connection to webcam. Try uploading a photo or video instead.")
                    break
                h, w = frame.shape[:2]
                if cached_size != (w, h):
                    cached_zones, cached_zone_err = _resolve_zones(
                        selected_zone_path, uploaded_zone_bytes, (w, h)
                    )
                    cached_size = (w, h)
                    if cached_zone_err:
                        st.error(f"{cached_zone_err} Showing raw detections.")
                    elif cached_zones is not None:
                        for warn in cached_zones.warnings:
                            st.warning(warn)

                detections, ms = detector.predict(frame, conf=conf_threshold)
                fps = 1000.0 / ms if ms > 0 else 0.0

                if cached_zones is not None and cached_zone_err is None:
                    raw_res = evaluate_frame_seats(
                        detections=detections,
                        zones=cached_zones,
                        method=method,
                        seat_width_cm=float(cfg["seat_width_cm"]),
                        min_item_width_cm=float(cfg["min_item_width_cm"]),
                        reservation_classes=cfg["reservation_classes"],
                        cleaning_classes=cfg["cleaning_classes"],
                    )
                    smoothed = smoother.update(raw_res, timestamp=time.monotonic() - t_start)
                    annotated = draw_annotations(
                        frame, detections, smoothed, cached_zones, fps=fps, show_boxes=show_boxes
                    )
                    stats_placeholder.markdown(
                        f"**Total Free:** {smoothed.total_free}/{smoothed.total_capacity}  |  "
                        f"**Occupied:** {smoothed.total_occupied}  |  "
                        f"**Reserved:** {smoothed.total_reserved}  |  "
                        f"**FPS:** {fps:.1f}"
                    )
                else:
                    annotated = draw_detections(frame, detections)
                    stats_placeholder.markdown(f"**Detections:** {len(detections)}  |  **FPS:** {fps:.1f}")

                frame_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
        finally:
            cap.release()


if __name__ == "__main__":
    main()
