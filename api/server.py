"""FastAPI real-time & offline inference backend for 'Ada Yang Duduk?'.

Exposes the 4 trained models in ``models/`` (YOLO11s, YOLO11s-P2, RT-DETR-L,
Faster R-CNN ResNet50-FPN v2) together with ``src/detector.py``, ``src/zones.py``,
``src/seat_logic.py``, and ``src/smoothing.py`` for the React web app.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Keep Ultralytics settings inside a local writable cache directory so Windows
# sandboxed or restricted %APPDATA% environments never fail with PermissionError.
_CACHE_DIR = ROOT_DIR / ".cache" / "ultralytics"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CACHE_DIR))

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.auto_zones import AutoZoneDetector, is_static_camera_sequence
from src.detector import SeatDetector, load_app_config
from src.seat_logic import (
    DEFAULT_CLEANING_CLASSES,
    DEFAULT_RESERVATION_CLASSES,
    Detection,
    FrameSeatResult,
    VALID_METHODS,
    evaluate_frame_seats,
)
from src.smoothing import TemporalSmoother
from src.zones import ZoneConfig, ZoneValidationError, load_zones, point_in_polygon

APP_CFG = load_app_config(ROOT_DIR / "configs" / "app.yaml")
MAX_UPLOAD_MB = int(APP_CFG.get("max_upload_mb", 200))
ZONES_DIR = ROOT_DIR / "configs" / "zones"
MODELS_DIR = ROOT_DIR / "models"

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "yolo11s": {
        "id": "yolo11s",
        "label": "YOLO11s",
        "paradigm": "One-Stage CNN",
        "weights": MODELS_DIR / "yolo11s_best.pt",
        "fallback": MODELS_DIR / "best.pt",
        "default_imgsz": 960,
        "fast_imgsz": 640,
        "map50": 0.568,
        "gpu_fps": 136.3,
    },
    "yolo11s-p2": {
        "id": "yolo11s-p2",
        "label": "YOLO11s-P2",
        "paradigm": "One-Stage CNN + P2 Head",
        "weights": MODELS_DIR / "yolo11s_p2_best.pt",
        "fallback": MODELS_DIR / "yolo11s_best.pt",
        "default_imgsz": 960,
        "fast_imgsz": 640,
        "map50": 0.547,
        "gpu_fps": 90.7,
    },
    "rtdetr-l": {
        "id": "rtdetr-l",
        "label": "RT-DETR-L",
        "paradigm": "Vision Transformer",
        "weights": MODELS_DIR / "rtdetr_l_best.pt",
        "fallback": MODELS_DIR / "yolo11s_best.pt",
        "default_imgsz": 640,
        "fast_imgsz": 640,
        "map50": 0.569,
        "gpu_fps": 61.2,
    },
    "fasterrcnn-r50-fpn-v2": {
        "id": "fasterrcnn-r50-fpn-v2",
        "label": "Faster R-CNN ResNet50-FPN v2",
        "paradigm": "Two-Stage CNN",
        "weights": MODELS_DIR / "fasterrcnn_best.pth",
        "fallback": None,
        "default_imgsz": 960,
        "fast_imgsz": 640,
        "map50": 0.662,
        "gpu_fps": 16.0,
    },
}

ACTIVE_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ModelManager:
    """Thread-safe lazy cache for the 4 fine-tuned object detectors."""

    def __init__(self) -> None:
        self._detectors: dict[str, SeatDetector] = {}
        self._load_lock = threading.Lock()
        self._infer_locks: dict[str, threading.Lock] = {}

    def resolve_weights_path(self, model_id: str) -> Path:
        spec = MODEL_REGISTRY.get(model_id)
        if spec is None:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown modelId '{model_id}'. Valid options: {list(MODEL_REGISTRY.keys())}",
            )
        primary: Path = spec["weights"]
        if primary.exists():
            return primary
        fallback: Path | None = spec.get("fallback")
        if fallback is not None and fallback.exists():
            return fallback
        return primary

    def get(self, model_id: str) -> tuple[SeatDetector, threading.Lock]:
        if model_id not in MODEL_REGISTRY:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown modelId '{model_id}'. Valid options: {list(MODEL_REGISTRY.keys())}",
            )
        with self._load_lock:
            if model_id not in self._detectors:
                weights_path = self.resolve_weights_path(model_id)
                spec = MODEL_REGISTRY[model_id]
                detector = SeatDetector(
                    weights=weights_path,
                    conf=float(APP_CFG.get("conf_threshold", 0.35)),
                    iou=float(APP_CFG.get("iou_threshold", 0.50)),
                    imgsz=int(spec["default_imgsz"]),
                    device=ACTIVE_DEVICE,
                )
                self._detectors[model_id] = detector
                self._infer_locks[model_id] = threading.Lock()
            return self._detectors[model_id], self._infer_locks[model_id]

    def status_list(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for mid, spec in MODEL_REGISTRY.items():
            wpath: Path = spec["weights"]
            out.append(
                {
                    "id": mid,
                    "label": spec["label"],
                    "paradigm": spec["paradigm"],
                    "weights": str(wpath.relative_to(ROOT_DIR)).replace("\\", "/"),
                    "exists": wpath.exists(),
                    "loaded": mid in self._detectors,
                    "map50": spec["map50"],
                    "gpuFps": spec["gpu_fps"],
                }
            )
        return out


MODEL_MANAGER = ModelManager()
AUTO_ZONE_DETECTOR = AutoZoneDetector(MODELS_DIR / "yolo11s.pt", device=ACTIVE_DEVICE)


def list_zone_files() -> list[dict[str, Any]]:
    """Discover all valid zone JSON files in configs/zones/ plus Auto-Detect & Detection Only."""
    zones_out: list[dict[str, Any]] = [
        {
            "id": "auto",
            "label": "Auto-Detect Seats & Tables (Zero-Config)",
            "camera_id": "auto_detected",
            "image_size": None,
            "bench_count": 0,
            "table_count": 0,
            "total_capacity": 0,
        },
        {
            "id": "none",
            "label": "Detection Only (No Zones)",
            "camera_id": None,
            "image_size": None,
            "bench_count": 0,
            "table_count": 0,
            "total_capacity": 0,
        },
    ]
    if not ZONES_DIR.exists():
        return zones_out

    for path in sorted(ZONES_DIR.glob("*.json")):
        try:
            zc = load_zones(path)
            total_cap = sum(b.capacity for b in zc.benches)
            zones_out.append(
                {
                    "id": path.name,
                    "label": f"{path.name} (Calibrated · {len(zc.benches)} benches)",
                    "camera_id": zc.camera_id,
                    "image_size": list(zc.image_size),
                    "bench_count": len(zc.benches),
                    "table_count": len(zc.tables),
                    "total_capacity": total_cap,
                }
            )
        except ZoneValidationError:
            continue
    return zones_out


def parse_config_payload(raw_config: str | None) -> dict[str, Any]:
    """Parse frontend InferenceConfig JSON with safe defaults."""
    defaults: dict[str, Any] = {
        "modelId": "yolo11s",
        "confThreshold": float(APP_CFG.get("conf_threshold", 0.35)),
        "iouThreshold": float(APP_CFG.get("iou_threshold", 0.50)),
        "method": str(APP_CFG.get("method", "gap")),
        "seatWidthCm": float(APP_CFG.get("seat_width_cm", 50)),
        "minItemWidthCm": float(APP_CFG.get("min_item_width_cm", 25)),
        "smoothingEnabled": True,
        "smoothingSeconds": float(APP_CFG.get("smoothing_seconds", 3)),
        "zoneConfigFile": "auto",
    }
    if not raw_config:
        return defaults
    try:
        parsed = json.loads(raw_config)
        if isinstance(parsed, dict):
            defaults.update(parsed)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid config JSON: {exc}") from exc

    if defaults["method"] not in VALID_METHODS:
        defaults["method"] = "gap"
    return defaults


def _load_scaled_zone(zone_file: str | None, width: int, height: int) -> ZoneConfig | None:
    if not zone_file or zone_file.strip().lower() in ("none", "auto", ""):
        return None
    safe_name = Path(zone_file).name
    path = ZONES_DIR / safe_name
    if not path.exists():
        return None
    try:
        return load_zones(path, image_size=(width, height))
    except ZoneValidationError:
        return None


def _build_slot_visuals(
    capacity: int,
    free: int,
    occupied: int,
    reserved: int,
    slot_statuses: list[str] | None = None,
) -> list[dict[str, Any]]:
    if slot_statuses and len(slot_statuses) == capacity:
        return [
            {
                "index": idx,
                "status": st if st in ("free", "occupied", "reserved") else "blocked",
            }
            for idx, st in enumerate(slot_statuses)
        ]

    slots: list[dict[str, Any]] = []
    for _ in range(min(capacity, occupied)):
        slots.append({"index": len(slots), "status": "occupied"})
    for _ in range(min(max(0, capacity - len(slots)), reserved)):
        slots.append({"index": len(slots), "status": "reserved"})
    for _ in range(min(max(0, capacity - len(slots)), free)):
        slots.append({"index": len(slots), "status": "free"})
    while len(slots) < capacity:
        slots.append({"index": len(slots), "status": "blocked"})
    return slots


def serialize_frame_evaluation(
    detections: list[Detection],
    width: int,
    height: int,
    zones: ZoneConfig | None,
    config: dict[str, Any],
    smoother: TemporalSmoother | None = None,
    timestamp: float | None = None,
    bench_kind_map: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int], list[str]]:
    """Serialize normalized detections and seat/table evaluation to frontend JSON schema."""
    inv_w = 1.0 / max(1, width)
    inv_h = 1.0 / max(1, height)

    class_counts = {"person": 0, "belonging": 0, "tableware": 0}
    det_payload: list[dict[str, Any]] = []
    for idx, d in enumerate(detections):
        if d.class_name in class_counts:
            class_counts[d.class_name] += 1
        x1, y1, x2, y2 = d.xyxy
        det_payload.append(
            {
                "id": f"det-{idx}",
                "cls": d.class_name,
                "confidence": round(float(d.confidence), 4),
                "x1": round(max(0.0, min(1.0, x1 * inv_w)), 5),
                "y1": round(max(0.0, min(1.0, y1 * inv_h)), 5),
                "x2": round(max(0.0, min(1.0, x2 * inv_w)), 5),
                "y2": round(max(0.0, min(1.0, y2 * inv_h)), 5),
            }
        )

    if zones is None:
        return det_payload, [], class_counts, []

    raw_result: FrameSeatResult = evaluate_frame_seats(
        detections=detections,
        zones=zones,
        method=str(config.get("method", "gap")),
        seat_width_cm=float(config.get("seatWidthCm", 50.0)),
        min_item_width_cm=float(config.get("minItemWidthCm", 25.0)),
        reservation_classes=DEFAULT_RESERVATION_CLASSES,
        cleaning_classes=DEFAULT_CLEANING_CLASSES,
    )

    if smoother is not None and bool(config.get("smoothingEnabled", True)):
        ts = time.monotonic() if timestamp is None else float(timestamp)
        seat_result = smoother.update(raw_result, ts)
    else:
        seat_result = raw_result

    bench_zone_map = {b.id: b for b in zones.benches}
    table_zone_map = {t.id: t for t in zones.tables}

    tables_payload: list[dict[str, Any]] = []
    covered_bench_ids: set[str] = set()

    for table_id, t_res in seat_result.tables.items():
        t_zone = table_zone_map.get(table_id)
        if t_zone is None:
            continue

        poly_norm = [
            [
                round(max(0.0, min(1.0, float(pt[0]) * inv_w)), 5),
                round(max(0.0, min(1.0, float(pt[1]) * inv_h)), 5),
            ]
            for pt in t_zone.polygon
        ]
        xs = [p[0] for p in poly_norm]
        ys = [p[1] for p in poly_norm]
        map_rect = {
            "x": round(min(xs) * 100.0, 2),
            "y": round(min(ys) * 100.0, 2),
            "w": round(max(8.0, (max(xs) - min(xs)) * 100.0), 2),
            "h": round(max(8.0, (max(ys) - min(ys)) * 100.0), 2),
        }

        tableware_count = sum(
            1
            for d in detections
            if d.class_name in DEFAULT_CLEANING_CLASSES
            and point_in_polygon(d.bottom_center, t_zone.polygon)
        )

        benches_list: list[dict[str, Any]] = []
        for bid in t_res.bench_ids:
            b_res = seat_result.benches.get(bid)
            b_zone = bench_zone_map.get(bid)
            if b_res is None or b_zone is None:
                continue
            covered_bench_ids.add(bid)
            corners_norm = [
                [
                    round(max(0.0, min(1.0, float(pt[0]) * inv_w)), 5),
                    round(max(0.0, min(1.0, float(pt[1]) * inv_h)), 5),
                ]
                for pt in b_zone.corners
            ]
            b_kind = (bench_kind_map or {}).get(b_res.bench_id, "bench")
            benches_list.append(
                {
                    "id": b_res.bench_id,
                    "tableId": table_id,
                    "kind": b_kind,
                    "lengthCm": round(float(b_res.length_cm), 1),
                    "capacity": int(b_res.capacity),
                    "free": int(b_res.free),
                    "occupied": int(b_res.occupied),
                    "reserved": int(b_res.reserved),
                    "slots": _build_slot_visuals(
                        b_res.capacity,
                        b_res.free,
                        b_res.occupied,
                        b_res.reserved,
                        b_res.slot_statuses,
                    ),
                    "corners": corners_norm,
                }
            )

        table_kind = (
            "chair"
            if benches_list and all(b["kind"] == "chair" for b in benches_list)
            else "bench"
        )
        tables_payload.append(
            {
                "id": table_id,
                "label": f"Meja {table_id} ({', '.join(t_res.bench_ids)})",
                "kind": table_kind,
                "benches": benches_list,
                "free": int(t_res.free),
                "occupied": int(t_res.occupied),
                "reserved": int(t_res.reserved),
                "capacity": int(t_res.capacity),
                "needsCleaning": bool(t_res.needs_cleaning),
                "tablewareCount": int(tableware_count),
                "polygon": poly_norm,
                "mapRect": map_rect,
            }
        )

    # Also include any unlinked benches so they are always visible in the UI
    for bid, b_res in seat_result.benches.items():
        if bid in covered_bench_ids:
            continue
        b_zone = bench_zone_map[bid]
        corners_norm = [
            [
                round(max(0.0, min(1.0, float(pt[0]) * inv_w)), 5),
                round(max(0.0, min(1.0, float(pt[1]) * inv_h)), 5),
            ]
            for pt in b_zone.corners
        ]
        xs = [p[0] for p in corners_norm]
        ys = [p[1] for p in corners_norm]
        tables_payload.append(
            {
                "id": f"Z-{bid}",
                "label": f"Bench {bid}",
                "kind": "bench",
                "benches": [
                    {
                        "id": b_res.bench_id,
                        "tableId": f"Z-{bid}",
                        "kind": "bench",
                        "lengthCm": round(float(b_res.length_cm), 1),
                        "capacity": int(b_res.capacity),
                        "free": int(b_res.free),
                        "occupied": int(b_res.occupied),
                        "reserved": int(b_res.reserved),
                        "slots": _build_slot_visuals(
                            b_res.capacity,
                            b_res.free,
                            b_res.occupied,
                            b_res.reserved,
                            b_res.slot_statuses,
                        ),
                        "corners": corners_norm,
                    }
                ],
                "free": int(b_res.free),
                "occupied": int(b_res.occupied),
                "reserved": int(b_res.reserved),
                "capacity": int(b_res.capacity),
                "needsCleaning": False,
                "tablewareCount": 0,
                "polygon": corners_norm,
                "mapRect": {
                    "x": round(min(xs) * 100.0, 2),
                    "y": round(min(ys) * 100.0, 2),
                    "w": round(max(8.0, (max(xs) - min(xs)) * 100.0), 2),
                    "h": round(max(8.0, (max(ys) - min(ys)) * 100.0), 2),
                },
            }
        )

    return det_payload, tables_payload, class_counts, list(zones.warnings)


# Per-camera temporal smoothers & auto-zone cache for live webcam streams
@dataclass
class _WebcamSmootherEntry:
    zone_file: str
    smoothing_seconds: float
    smoother: TemporalSmoother


@dataclass
class _AutoZoneCacheEntry:
    zones: ZoneConfig
    kind_map: dict[str, str]
    image_size: tuple[int, int]
    updated_at: float


_WEBCAM_SMOOTHERS: dict[str, _WebcamSmootherEntry] = {}
_WEBCAM_SMOOTHERS_LOCK = threading.Lock()
_AUTO_ZONE_CACHE: dict[str, _AutoZoneCacheEntry] = {}
_AUTO_ZONE_CACHE_LOCK = threading.Lock()


def _get_live_auto_zones(
    camera_id: str,
    frame_bgr: np.ndarray,
    seat_width_cm: float,
    detections: list[Detection],
    refresh_interval_sec: float = 2.0,
) -> tuple[ZoneConfig, dict[str, str]]:
    h, w = frame_bgr.shape[:2]
    now = time.monotonic()
    with _AUTO_ZONE_CACHE_LOCK:
        cached = _AUTO_ZONE_CACHE.get(camera_id)
        if (
            cached is not None
            and cached.image_size == (w, h)
            and (now - cached.updated_at) < refresh_interval_sec
        ):
            return cached.zones, cached.kind_map

    zones, kind_map = AUTO_ZONE_DETECTOR.build_zones_for_image(
        frame_bgr,
        seat_width_cm=seat_width_cm,
        person_detections=detections,
        conf=0.25,
        imgsz=512 if ACTIVE_DEVICE == "cpu" else 640,
    )
    with _AUTO_ZONE_CACHE_LOCK:
        _AUTO_ZONE_CACHE[camera_id] = _AutoZoneCacheEntry(
            zones=zones,
            kind_map=kind_map,
            image_size=(w, h),
            updated_at=now,
        )
    return zones, kind_map


def _get_webcam_smoother(camera_id: str, zone_file: str, smoothing_seconds: float) -> TemporalSmoother:
    with _WEBCAM_SMOOTHERS_LOCK:
        entry = _WEBCAM_SMOOTHERS.get(camera_id)
        if (
            entry is None
            or entry.zone_file != zone_file
            or abs(entry.smoothing_seconds - smoothing_seconds) > 1e-6
        ):
            entry = _WebcamSmootherEntry(
                zone_file=zone_file,
                smoothing_seconds=smoothing_seconds,
                smoother=TemporalSmoother(smoothing_seconds=max(0.0, smoothing_seconds)),
            )
            _WEBCAM_SMOOTHERS[camera_id] = entry
        return entry.smoother


# Live Network CCTV Stream Workers (RTSP / HTTP MJPEG / HLS)
@dataclass
class StreamWorker:
    stream_id: str
    stream_url: str
    config: dict[str, Any]
    stop_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    latest_jpeg: bytes | None = None
    latest_state: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    thread: threading.Thread | None = None


_STREAMS: dict[str, StreamWorker] = {}
_STREAMS_LOCK = threading.Lock()


def _stream_worker_loop(worker: StreamWorker, cap: cv2.VideoCapture) -> None:
    smoother: TemporalSmoother | None = None
    last_zone_key = ""
    last_smooth_sec = -1.0

    try:
        while not worker.stop_event.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.15)
                continue

            h, w = frame.shape[:2]
            with worker.lock:
                cfg = dict(worker.config)

            model_id = str(cfg.get("modelId", "yolo11s"))
            detector, infer_lock = MODEL_MANAGER.get(model_id)
            spec = MODEL_REGISTRY[model_id]
            use_imgsz = int(spec["fast_imgsz"] if ACTIVE_DEVICE == "cpu" else spec["default_imgsz"])

            with infer_lock:
                detections, infer_ms = detector.predict(
                    frame,
                    conf=float(cfg.get("confThreshold", 0.35)),
                    iou=float(cfg.get("iouThreshold", 0.50)),
                    imgsz=use_imgsz,
                )

            zone_file = str(cfg.get("zoneConfigFile", "auto"))
            smooth_sec = float(cfg.get("smoothingSeconds", 3.0))
            kind_map: dict[str, str] | None = None
            if zone_file.strip().lower() == "auto":
                zones, kind_map = _get_live_auto_zones(
                    camera_id=worker.stream_id,
                    frame_bgr=frame,
                    seat_width_cm=float(cfg.get("seatWidthCm", 50.0)),
                    detections=detections,
                    refresh_interval_sec=4.0,
                )
            else:
                zones = _load_scaled_zone(zone_file, w, h)
            if smoother is None or zone_file != last_zone_key or abs(smooth_sec - last_smooth_sec) > 1e-6:
                smoother = TemporalSmoother(smoothing_seconds=max(0.0, smooth_sec))
                last_zone_key = zone_file
                last_smooth_sec = smooth_sec

            det_payload, tables_payload, class_counts, zone_warnings = serialize_frame_evaluation(
                detections=detections,
                width=w,
                height=h,
                zones=zones,
                config=cfg,
                smoother=smoother,
                timestamp=time.monotonic(),
                bench_kind_map=kind_map,
            )

            ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            fps = round(1000.0 / max(1.0, infer_ms), 1)
            with worker.lock:
                if ok_jpg:
                    worker.latest_jpeg = buf.tobytes()
                worker.latest_state = {
                    "streamId": worker.stream_id,
                    "status": "online",
                    "device": ACTIVE_DEVICE,
                    "modelId": model_id,
                    "imageSize": [w, h],
                    "latencyMs": round(infer_ms, 1),
                    "fps": fps,
                    "detections": det_payload,
                    "tables": tables_payload,
                    "classCounts": class_counts,
                    "zoneApplied": zones is not None,
                    "zoneWarnings": zone_warnings,
                    "updatedAt": time.time(),
                }
    except Exception as exc:  # pragma: no cover - network stream resilience
        with worker.lock:
            worker.error = str(exc)
            worker.latest_state["status"] = "error"
            worker.latest_state["error"] = str(exc)
    finally:
        cap.release()


class StreamConnectRequest(BaseModel):
    cameraId: str
    streamUrl: str
    config: dict[str, Any] = {}


class StreamConfigPatch(BaseModel):
    config: dict[str, Any]


app = FastAPI(
    title="Ada Yang Duduk? — Computer Vision Inference API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": ACTIVE_DEVICE,
        "torchCuda": torch.cuda.is_available(),
        "models": MODEL_MANAGER.status_list(),
        "zones": list_zone_files(),
    }


@app.get("/api/v1/zones")
def get_zones() -> dict[str, Any]:
    return {"zones": list_zone_files()}


@app.post("/api/v1/infer/image")
async def infer_image(
    file: UploadFile = File(...),
    config: str | None = Form(default=None),
    imgsz: int | None = Form(default=None),
) -> dict[str, Any]:
    cfg = parse_config_payload(config)
    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB} MB limit.")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image file.")

    h, w = image.shape[:2]
    model_id = str(cfg["modelId"])
    detector, infer_lock = MODEL_MANAGER.get(model_id)
    spec = MODEL_REGISTRY[model_id]
    use_imgsz = int(imgsz if imgsz is not None else spec["default_imgsz"])

    with infer_lock:
        detections, infer_ms = detector.predict(
            image,
            conf=float(cfg["confThreshold"]),
            iou=float(cfg["iouThreshold"]),
            imgsz=use_imgsz,
        )

    zone_file = str(cfg.get("zoneConfigFile", "auto")).strip()
    kind_map: dict[str, str] | None = None
    if zone_file.lower() == "auto":
        zones, kind_map = AUTO_ZONE_DETECTOR.build_zones_for_image(
            image,
            seat_width_cm=float(cfg.get("seatWidthCm", 50.0)),
            person_detections=detections,
            conf=0.24,
            imgsz=640 if ACTIVE_DEVICE == "cpu" else 960,
        )
    else:
        zones = _load_scaled_zone(zone_file, w, h)

    det_payload, tables_payload, class_counts, zone_warnings = serialize_frame_evaluation(
        detections=detections,
        width=w,
        height=h,
        zones=zones,
        config=cfg,
        smoother=None,
        bench_kind_map=kind_map,
    )

    fps = round(1000.0 / max(1.0, infer_ms), 1)
    return {
        "source": "fastapi",
        "device": ACTIVE_DEVICE,
        "modelId": model_id,
        "weights": detector.active_weights,
        "imageSize": [w, h],
        "latencyMs": round(infer_ms, 1),
        "fps": fps,
        "detections": det_payload,
        "tables": tables_payload,
        "classCounts": class_counts,
        "zoneApplied": zones is not None,
        "zoneWarnings": zone_warnings,
    }


@app.post("/api/v1/infer/video")
async def infer_video(
    file: UploadFile = File(...),
    config: str | None = Form(default=None),
    sample_fps: float = Form(default=2.0),
    max_frames: int | None = Form(default=None),
) -> dict[str, Any]:
    """Process an uploaded video and return timestamped per-frame detections & seat counts."""
    cfg = parse_config_payload(config)
    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Video exceeds {MAX_UPLOAD_MB} MB limit.")

    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open uploaded video file.")

        video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if video_fps <= 0.1 or not np.isfinite(video_fps):
            video_fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        model_id = str(cfg["modelId"])
        detector, infer_lock = MODEL_MANAGER.get(model_id)
        spec = MODEL_REGISTRY[model_id]

        # Cap sampled frame count cleanly on CPU (especially for Faster R-CNN)
        if max_frames is None:
            if ACTIVE_DEVICE == "cuda":
                cap_frames = 180
            elif model_id == "fasterrcnn-r50-fpn-v2":
                cap_frames = 12
            elif model_id == "rtdetr-l":
                cap_frames = 25
            else:
                cap_frames = 45
        else:
            cap_frames = max(1, min(300, int(max_frames)))

        use_imgsz = int(spec["fast_imgsz"] if ACTIVE_DEVICE == "cpu" else spec["default_imgsz"])
        desired_fps = max(0.25, min(10.0, float(sample_fps)))

        if total_frames > 0:
            duration_sec = total_frames / video_fps
            stride = max(1, int(round(video_fps / desired_fps)))
            indices = list(range(0, total_frames, stride))
            if len(indices) > cap_frames:
                indices = [int(round(i)) for i in np.linspace(0, total_frames - 1, cap_frames)]
        else:
            duration_sec = 0.0
            indices = list(range(0, cap_frames * int(max(1, round(video_fps / desired_fps))), int(max(1, round(video_fps / desired_fps)))))

        zone_file = str(cfg.get("zoneConfigFile", "auto")).strip()
        is_auto_zone = zone_file.lower() == "auto"
        zones: ZoneConfig | None = None
        kind_map: dict[str, str] | None = None
        auto_is_static = True

        # For Auto-Detect on video, probe up to 4 evenly spaced frames first to detect
        # static vs moving camera & build consensus zero-flicker zones for static cameras.
        if is_auto_zone and indices:
            probe_count = min(4, len(indices))
            probe_idxs = sorted({indices[int(round(i))] for i in np.linspace(0, len(indices) - 1, probe_count)})
            probe_frames: list[np.ndarray] = []
            for pidx in probe_idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, pidx)
                ok_p, pframe = cap.read()
                if ok_p and pframe is not None:
                    probe_frames.append(pframe)
            if probe_frames:
                auto_is_static = is_static_camera_sequence(probe_frames)
                if auto_is_static:
                    zones, kind_map = AUTO_ZONE_DETECTOR.build_consensus_zones_for_frames(
                        probe_frames,
                        seat_width_cm=float(cfg.get("seatWidthCm", 50.0)),
                        conf=0.25,
                        imgsz=640,
                    )

        smoother = TemporalSmoother(smoothing_seconds=max(0.0, float(cfg.get("smoothingSeconds", 3.0))))
        frames_out: list[dict[str, Any]] = []
        latencies: list[float] = []
        zone_warnings: list[str] = []

        for fidx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            fh, fw = frame.shape[:2]
            if width == 0 or height == 0:
                width, height = fw, fh

            t_sec = round(fidx / video_fps, 3)
            with infer_lock:
                detections, infer_ms = detector.predict(
                    frame,
                    conf=float(cfg["confThreshold"]),
                    iou=float(cfg["iouThreshold"]),
                    imgsz=use_imgsz,
                )
            latencies.append(infer_ms)

            frame_zones = zones
            frame_kind_map = kind_map
            use_smoother: TemporalSmoother | None = smoother

            if is_auto_zone and not auto_is_static:
                frame_zones, frame_kind_map = AUTO_ZONE_DETECTOR.build_zones_for_image(
                    frame,
                    seat_width_cm=float(cfg.get("seatWidthCm", 50.0)),
                    person_detections=detections,
                    conf=0.25,
                    imgsz=512 if ACTIVE_DEVICE == "cpu" else 640,
                )
                use_smoother = None
            elif not is_auto_zone and zones is None and zone_file.lower() not in ("", "none"):
                zones = _load_scaled_zone(zone_file, fw, fh)
                frame_zones = zones

            det_payload, tables_payload, class_counts, zw = serialize_frame_evaluation(
                detections=detections,
                width=fw,
                height=fh,
                zones=frame_zones,
                config=cfg,
                smoother=use_smoother,
                timestamp=t_sec,
                bench_kind_map=frame_kind_map,
            )
            if zw and not zone_warnings:
                zone_warnings = zw

            frames_out.append(
                {
                    "timeSec": t_sec,
                    "detections": det_payload,
                    "tables": tables_payload,
                    "classCounts": class_counts,
                }
            )

        cap.release()

        if not frames_out:
            raise HTTPException(status_code=400, detail="No readable video frames found in upload.")

        if duration_sec <= 0:
            duration_sec = frames_out[-1]["timeSec"]

        avg_latency = float(np.mean(latencies)) if latencies else 0.0
        avg_fps = round(1000.0 / max(1.0, avg_latency), 1)
        effective_sample_fps = round(len(frames_out) / max(0.1, duration_sec), 2)

        return {
            "source": "fastapi",
            "device": ACTIVE_DEVICE,
            "modelId": model_id,
            "weights": detector.active_weights,
            "imageSize": [width, height],
            "durationSec": round(duration_sec, 3),
            "videoFps": round(video_fps, 2),
            "sampleFps": effective_sample_fps,
            "totalFramesSampled": len(frames_out),
            "avgLatencyMs": round(avg_latency, 1),
            "avgFps": avg_fps,
            "frames": frames_out,
            "zoneApplied": zones is not None,
            "zoneWarnings": zone_warnings,
        }
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@app.post("/api/v1/infer/frame")
async def infer_live_frame(
    file: UploadFile = File(...),
    config: str | None = Form(default=None),
    camera_id: str = Form(default="WEBCAM-1"),
) -> dict[str, Any]:
    """Low-latency single frame inference for live browser webcam streams."""
    cfg = parse_config_payload(config)
    raw_bytes = await file.read()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode webcam frame.")

    h, w = frame.shape[:2]
    model_id = str(cfg["modelId"])
    detector, infer_lock = MODEL_MANAGER.get(model_id)
    spec = MODEL_REGISTRY[model_id]
    use_imgsz = int(spec["fast_imgsz"] if ACTIVE_DEVICE == "cpu" else spec["default_imgsz"])

    with infer_lock:
        detections, infer_ms = detector.predict(
            frame,
            conf=float(cfg["confThreshold"]),
            iou=float(cfg["iouThreshold"]),
            imgsz=use_imgsz,
        )

    zone_file = str(cfg.get("zoneConfigFile", "auto")).strip()
    kind_map: dict[str, str] | None = None
    if zone_file.lower() == "auto":
        zones, kind_map = _get_live_auto_zones(
            camera_id=camera_id,
            frame_bgr=frame,
            seat_width_cm=float(cfg.get("seatWidthCm", 50.0)),
            detections=detections,
            refresh_interval_sec=2.0,
        )
    else:
        zones = _load_scaled_zone(zone_file, w, h)

    smoother = _get_webcam_smoother(
        camera_id=camera_id,
        zone_file=zone_file,
        smoothing_seconds=float(cfg.get("smoothingSeconds", 3.0)),
    )

    det_payload, tables_payload, class_counts, zone_warnings = serialize_frame_evaluation(
        detections=detections,
        width=w,
        height=h,
        zones=zones,
        config=cfg,
        smoother=smoother,
        timestamp=time.monotonic(),
        bench_kind_map=kind_map,
    )

    fps = round(1000.0 / max(1.0, infer_ms), 1)
    return {
        "source": "fastapi",
        "device": ACTIVE_DEVICE,
        "cameraId": camera_id,
        "modelId": model_id,
        "imageSize": [w, h],
        "latencyMs": round(infer_ms, 1),
        "fps": fps,
        "detections": det_payload,
        "tables": tables_payload,
        "classCounts": class_counts,
        "zoneApplied": zones is not None,
        "zoneWarnings": zone_warnings,
    }


@app.post("/api/v1/streams/connect")
def connect_stream(req: StreamConnectRequest) -> dict[str, Any]:
    """Open a real RTSP / HTTP MJPEG / HLS network CCTV stream on the backend."""
    url = req.streamUrl.strip()
    if not (url.startswith("rtsp://") or url.startswith("http://") or url.startswith("https://")):
        raise HTTPException(status_code=400, detail="Stream URL must start with rtsp://, http://, or https://")

    cap = cv2.VideoCapture(url)
    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4500)
    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4500)
    ok = cap.isOpened()
    first_frame = None
    if ok:
        ret, frame = cap.read()
        if ret and frame is not None:
            first_frame = frame
        else:
            ok = False

    if not ok or first_frame is None:
        cap.release()
        raise HTTPException(
            status_code=502,
            detail=f"Cannot open network CCTV stream at '{url}'. Verify camera IP, port, credentials, and network reachability.",
        )

    stream_id = req.cameraId.strip() or f"CCTV-{int(time.time())}"
    cfg = parse_config_payload(json.dumps(req.config))

    with _STREAMS_LOCK:
        existing = _STREAMS.pop(stream_id, None)
        if existing is not None:
            existing.stop_event.set()

        worker = StreamWorker(stream_id=stream_id, stream_url=url, config=cfg)
        ok_jpg, buf = cv2.imencode(".jpg", first_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok_jpg:
            worker.latest_jpeg = buf.tobytes()
        fh, fw = first_frame.shape[:2]
        worker.latest_state = {
            "streamId": stream_id,
            "status": "online",
            "device": ACTIVE_DEVICE,
            "modelId": cfg["modelId"],
            "imageSize": [fw, fh],
            "latencyMs": 0.0,
            "fps": 0.0,
            "detections": [],
            "tables": [],
            "classCounts": {"person": 0, "belonging": 0, "tableware": 0},
            "zoneApplied": False,
            "zoneWarnings": [],
            "updatedAt": time.time(),
        }
        t = threading.Thread(target=_stream_worker_loop, args=(worker, cap), daemon=True)
        worker.thread = t
        _STREAMS[stream_id] = worker
        t.start()

    return {
        "streamId": stream_id,
        "status": "online",
        "mjpegUrl": f"/api/v1/streams/{stream_id}/mjpeg",
        "stateUrl": f"/api/v1/streams/{stream_id}/state",
        "imageSize": [fw, fh],
    }


@app.patch("/api/v1/streams/{stream_id}/config")
def update_stream_config(stream_id: str, patch: StreamConfigPatch) -> dict[str, Any]:
    with _STREAMS_LOCK:
        worker = _STREAMS.get(stream_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=f"Stream '{stream_id}' not found.")
    with worker.lock:
        worker.config.update(patch.config)
    return {"streamId": stream_id, "updated": True}


@app.get("/api/v1/streams/{stream_id}/state")
def get_stream_state(stream_id: str) -> dict[str, Any]:
    with _STREAMS_LOCK:
        worker = _STREAMS.get(stream_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=f"Stream '{stream_id}' not found.")
    with worker.lock:
        return dict(worker.latest_state)


@app.get("/api/v1/streams/{stream_id}/mjpeg")
def stream_mjpeg(stream_id: str) -> StreamingResponse:
    with _STREAMS_LOCK:
        worker = _STREAMS.get(stream_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=f"Stream '{stream_id}' not found.")

    def _gen():
        while not worker.stop_event.is_set():
            with worker.lock:
                frame_bytes = worker.latest_jpeg
            if frame_bytes is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
            time.sleep(0.08)

    return StreamingResponse(
        _gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.delete("/api/v1/streams/{stream_id}")
def disconnect_stream(stream_id: str) -> dict[str, Any]:
    with _STREAMS_LOCK:
        worker = _STREAMS.pop(stream_id, None)
    if worker is not None:
        worker.stop_event.set()
    return {"streamId": stream_id, "disconnected": True}
