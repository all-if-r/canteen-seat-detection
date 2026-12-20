"""Drawing utilities for detections, bench/table seat zones, and HUD summary."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from src.seat_logic import Detection, FrameSeatResult
from src.zones import ZoneConfig, project_interval_to_image

# BGR colors matching README Section 2
STATUS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "free": (113, 204, 46),           # Green
    "occupied": (60, 76, 231),        # Red
    "reserved": (15, 196, 241),       # Yellow
    "needs_cleaning": (219, 152, 52), # Blue
}

CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (60, 76, 231),
    "belonging": (15, 196, 241),
    "bag": (15, 196, 241),
    "helmet": (0, 165, 255),
    "jacket": (40, 210, 255),
    "laptop": (180, 130, 240),
    "tableware": (219, 152, 52),
}


def _draw_label_box(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.55,
    thickness: int = 1,
) -> None:
    """Draw readable text with a filled rounded-style rectangular background."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    pad = 4
    x1 = max(0, x)
    y1 = max(0, y - th - pad * 2)
    x2 = min(image.shape[1] - 1, x1 + tw + pad * 2)
    y2 = min(image.shape[0] - 1, y1 + th + baseline + pad * 2)
    cv2.rectangle(image, (x1, y1), (x2, y2), bg_color, -1)
    cv2.putText(
        image,
        text,
        (x1 + pad, y2 - baseline - pad),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def draw_detections(
    image: np.ndarray,
    detections: Sequence[Detection],
    thickness: int = 2,
) -> np.ndarray:
    """Draw detection bounding boxes, class labels, and confidence scores on a copy of ``image``."""
    canvas = image.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.xyxy)
        color = CLASS_COLORS_BGR.get(det.class_name, (200, 200, 200))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = f"{det.class_name} {det.confidence:.2f}"
        text_color = (20, 20, 20) if det.class_name in ("belonging", "bag", "jacket") else (255, 255, 255)
        _draw_label_box(canvas, label, (x1, max(20, y1)), color, text_color=text_color, font_scale=0.5)
    return canvas


def _draw_summary_panel(
    canvas: np.ndarray,
    seat_result: FrameSeatResult,
    fps: float | None = None,
) -> None:
    """Draw a compact translucent summary panel in the top-left corner."""
    lines: list[tuple[str, tuple[int, int, int]]] = [
        ("Ada Yang Duduk?", (255, 255, 255)),
        (
            f"Total Free: {seat_result.total_free}/{seat_result.total_capacity}  "
            f"(Occ: {seat_result.total_occupied}, Res: {seat_result.total_reserved})",
            (130, 235, 130),
        ),
    ]
    if seat_result.tables:
        for table_res in seat_result.tables.values():
            clean_tag = " [CLEAN]" if table_res.needs_cleaning else ""
            color = STATUS_COLORS_BGR[table_res.status]
            lines.append(
                (f"Table {table_res.table_id}: {table_res.free}/{table_res.capacity} free{clean_tag}", color)
            )
    else:
        for bench_res in seat_result.benches.values():
            color = STATUS_COLORS_BGR[bench_res.status]
            lines.append((f"Bench {bench_res.bench_id}: {bench_res.free}/{bench_res.capacity} free", color))

    if fps is not None and fps > 0:
        lines.append((f"FPS: {fps:.1f}  |  Method: {seat_result.method}", (220, 220, 220)))
    else:
        lines.append((f"Method: {seat_result.method}", (220, 220, 220)))

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
    line_height = 22
    pad = 10

    max_w = max(cv2.getTextSize(txt, font, font_scale, 1)[0][0] for txt, _ in lines)
    panel_w = min(canvas.shape[1] - 20, max_w + pad * 2 + 12)
    panel_h = min(canvas.shape[0] - 20, len(lines) * line_height + pad * 2 + 18)

    x1, y1 = 12, 12
    x2, y2 = x1 + panel_w, y1 + panel_h
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (25, 25, 28), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, dst=canvas)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (90, 90, 95), 1)

    y_cursor = y1 + pad + 14
    for idx, (text, color) in enumerate(lines):
        thickness = 2 if idx == 0 else 1
        cv2.putText(
            canvas,
            text,
            (x1 + pad, y_cursor),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        y_cursor += line_height

    # Compact legend strip at bottom of panel
    legend_items = [
        ("Free", STATUS_COLORS_BGR["free"]),
        ("Occ", STATUS_COLORS_BGR["occupied"]),
        ("Res", STATUS_COLORS_BGR["reserved"]),
        ("Clean", STATUS_COLORS_BGR["needs_cleaning"]),
    ]
    lx = x1 + pad
    ly = y2 - 8
    for name, color in legend_items:
        cv2.rectangle(canvas, (lx, ly - 9), (lx + 10, ly + 1), color, -1)
        cv2.putText(canvas, name, (lx + 14, ly), font, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
        lx += 62


def draw_annotations(
    image: np.ndarray,
    detections: Sequence[Detection],
    seat_result: FrameSeatResult,
    zones: ZoneConfig,
    fps: float | None = None,
    show_boxes: bool = True,
    alpha: float = 0.35,
) -> np.ndarray:
    """Render bench/table overlays, occupied intervals, detection boxes, and summary panel.

    Args:
        image: Input BGR frame.
        detections: Detected objects for the frame.
        seat_result: Computed ``FrameSeatResult`` (raw or smoothed).
        zones: ``ZoneConfig`` scaled to the image dimensions.
        fps: Optional processing speed in frames per second.
        show_boxes: Whether to draw object bounding boxes and labels.
        alpha: Opacity for semi-transparent polygon fills.

    Returns:
        Annotated copy of ``image`` (BGR).
    """
    canvas = image.copy()
    overlay = image.copy()

    # 1. Draw table polygons (highlighted blue when needs cleaning)
    for table in zones.tables:
        t_res = seat_result.tables.get(table.id)
        pts = np.round(table.polygon).astype(np.int32)
        if t_res is not None and t_res.needs_cleaning:
            cv2.fillPoly(overlay, [pts], STATUS_COLORS_BGR["needs_cleaning"])

    # 2. Draw bench polygons + projected occupied/reserved intervals
    for bench in zones.benches:
        b_res = seat_result.benches.get(bench.id)
        pts = np.round(bench.corners).astype(np.int32)
        if b_res is None:
            continue

        # Base polygon fill: green when free seats remain, else primary bench status color
        base_color = STATUS_COLORS_BGR["free"] if b_res.free > 0 else STATUS_COLORS_BGR[b_res.status]
        cv2.fillPoly(overlay, [pts], base_color)

        # Paint individual occupied (red) / reserved (yellow) intervals along the bench
        for iv in b_res.intervals:
            quad = project_interval_to_image(iv.start_cm, iv.end_cm, bench)
            q_pts = np.round(quad).astype(np.int32)
            cv2.fillPoly(overlay, [q_pts], STATUS_COLORS_BGR[iv.kind])

    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)

    # 3. Crisp outlines & labels for tables and benches
    for table in zones.tables:
        t_res = seat_result.tables.get(table.id)
        pts = np.round(table.polygon).astype(np.int32)
        if t_res is not None and t_res.needs_cleaning:
            color = STATUS_COLORS_BGR["needs_cleaning"]
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=3)
            cx, cy = np.mean(pts, axis=0).astype(int)
            _draw_label_box(canvas, f"{table.id}: NEEDS CLEANING", (int(cx) - 70, int(cy)), color, font_scale=0.52)
        else:
            cv2.polylines(canvas, [pts], isClosed=True, color=(180, 180, 180), thickness=1)

    for bench in zones.benches:
        b_res = seat_result.benches.get(bench.id)
        pts = np.round(bench.corners).astype(np.int32)
        color = STATUS_COLORS_BGR[b_res.status] if b_res is not None else (200, 200, 200)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

        if b_res is not None:
            cx, cy = np.mean(pts, axis=0).astype(int)
            badge = f"{bench.id}: {b_res.free}/{bench.capacity} free"
            if b_res.reserved > 0:
                badge += f" ({b_res.reserved} res)"
            text_color = (20, 20, 20) if b_res.status == "reserved" else (255, 255, 255)
            _draw_label_box(canvas, badge, (int(cx) - 65, int(cy) + 8), color, text_color=text_color, font_scale=0.52)

    # 4. Detection bounding boxes
    if show_boxes and detections:
        canvas = draw_detections(canvas, detections)

    # 5. Summary HUD panel
    _draw_summary_panel(canvas, seat_result, fps=fps)
    return canvas
