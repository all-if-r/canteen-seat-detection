"""Zero-config automatic seat & table zone discovery using COCO furniture detection.

Uses pretrained COCO ``yolo11s.pt`` (classes: bench, chair, couch, dining table)
to automatically synthesize a valid ``ZoneConfig`` (``BenchZone`` + ``TableZone``)
for any camera angle without requiring manual 4-point polygon annotation.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.seat_logic import Detection
from src.zones import (
    BenchZone,
    DEFAULT_BENCH_DEPTH_CM,
    TableZone,
    ZoneConfig,
    compute_bench_homography,
)

# COCO class IDs for canteen seating & tables
COCO_BENCH_ID = 13
COCO_CHAIR_ID = 56
COCO_COUCH_ID = 57
COCO_TABLE_ID = 60
FURNITURE_CLASS_IDS: tuple[int, ...] = (
    COCO_BENCH_ID,
    COCO_CHAIR_ID,
    COCO_COUCH_ID,
    COCO_TABLE_ID,
)


@dataclass
class RawFurnitureBox:
    """Single furniture detection from the COCO detector."""

    kind: str  # "chair" | "bench" | "table"
    confidence: float
    xyxy: tuple[float, float, float, float]

    @property
    def width(self) -> float:
        return max(1.0, self.xyxy[2] - self.xyxy[0])

    @property
    def height(self) -> float:
        return max(1.0, self.xyxy[3] - self.xyxy[1])

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.xyxy[0] + self.xyxy[2]), 0.5 * (self.xyxy[1] + self.xyxy[3]))

    @property
    def area(self) -> float:
        return self.width * self.height


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _nms_boxes(boxes: list[RawFurnitureBox], iou_thresh: float = 0.45) -> list[RawFurnitureBox]:
    """Greedy confidence-sorted NMS on furniture boxes."""
    ordered = sorted(boxes, key=lambda b: b.confidence, reverse=True)
    kept: list[RawFurnitureBox] = []
    for cand in ordered:
        if any(_iou(cand.xyxy, prev.xyxy) >= iou_thresh for prev in kept):
            continue
        kept.append(cand)
    return kept


def _estimate_bench_capacity(
    box: RawFurnitureBox,
    image_w: int,
    person_detections: Sequence[Detection] | None = None,
) -> int:
    """Estimate realistic seat capacity (1..4) for a detected bench/couch."""
    if box.kind == "chair":
        return 1

    # Compare bench width against typical person width at similar vertical depth if available
    if person_detections:
        by = box.center[1]
        nearby_widths = [
            max(1.0, d.xyxy[2] - d.xyxy[0])
            for d in person_detections
            if d.class_name == "person"
            and abs(0.5 * (d.xyxy[1] + d.xyxy[3]) - by) <= 0.35 * max(1.0, by) + 120.0
        ]
        if not nearby_widths:
            nearby_widths = [
                max(1.0, d.xyxy[2] - d.xyxy[0])
                for d in person_detections
                if d.class_name == "person"
            ]
        if nearby_widths:
            median_pw = float(np.median(nearby_widths))
            if median_pw > 8.0:
                est = int(round(box.width / max(median_pw * 0.95, 1.0)))
                return max(2, min(4, est))

    # Fallback heuristic based on relative image width & aspect ratio
    rel_w = box.width / max(1.0, float(image_w))
    if rel_w >= 0.30:
        return 4
    if rel_w >= 0.18:
        return 3
    return 2


def _rect_corners(
    xyxy: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    expand_top_ratio: float = 0.12,
) -> np.ndarray:
    """Build [FL, FR, BR, BL] corners from a bounding box with slight upward seat margin."""
    x1, y1, x2, y2 = xyxy
    h = max(4.0, y2 - y1)
    y1_exp = max(0.0, y1 - expand_top_ratio * h)
    x1_c = max(0.0, min(float(img_w - 2), x1))
    x2_c = max(x1_c + 2.0, min(float(img_w - 1), x2))
    y1_c = max(0.0, min(float(img_h - 2), y1_exp))
    y2_c = max(y1_c + 2.0, min(float(img_h - 1), y2))
    return np.array(
        [
            [x1_c, y2_c],  # front-left
            [x2_c, y2_c],  # front-right
            [x2_c, y1_c],  # back-right
            [x1_c, y1_c],  # back-left
        ],
        dtype=np.float32,
    )


def build_auto_zone_config(
    furniture_boxes: Sequence[RawFurnitureBox],
    image_size: tuple[int, int],
    seat_width_cm: float = 50.0,
    person_detections: Sequence[Detection] | None = None,
    camera_id: str = "auto_detected",
) -> tuple[ZoneConfig, dict[str, str]]:
    """Convert raw COCO furniture boxes into a validated ``ZoneConfig`` + bench kind map."""
    img_w, img_h = int(image_size[0]), int(image_size[1])
    min_dim_px = max(14.0, min(img_w, img_h) * 0.025)

    # Filter out tiny noisy background detections
    valid = [
        b
        for b in furniture_boxes
        if b.width >= min_dim_px and b.height >= min_dim_px and b.area < 0.85 * img_w * img_h
    ]

    raw_seats = [b for b in valid if b.kind in ("chair", "bench")]
    raw_tables = [b for b in valid if b.kind == "table"]

    seats = _nms_boxes(raw_seats, iou_thresh=0.45)
    tables = _nms_boxes(raw_tables, iou_thresh=0.45)

    # Remove table boxes that are almost identical duplicates of a higher-confidence bench box
    dedup_tables: list[RawFurnitureBox] = []
    for t in tables:
        overlap_bench = next((s for s in seats if _iou(t.xyxy, s.xyxy) >= 0.72), None)
        if overlap_bench is not None and overlap_bench.confidence >= t.confidence:
            continue
        dedup_tables.append(t)
    tables = dedup_tables

    # Sort seats top-to-bottom, left-to-right for deterministic human-readable IDs
    seats.sort(key=lambda b: (round(b.center[1] / max(1, img_h), 1), b.center[0]))
    tables.sort(key=lambda b: (round(b.center[1] / max(1, img_h), 1), b.center[0]))

    bench_zones: list[BenchZone] = []
    bench_kind_map: dict[str, str] = {}
    bench_boxes: dict[str, RawFurnitureBox] = {}

    chair_idx = 0
    bench_idx = 0

    for sb in seats:
        if sb.kind == "chair":
            chair_idx += 1
            bid = f"C{chair_idx}"
            cap = 1
        else:
            bench_idx += 1
            bid = f"B{bench_idx}"
            cap = _estimate_bench_capacity(sb, img_w, person_detections)

        length_cm = float(cap * max(35.0, seat_width_cm))
        corners = _rect_corners(sb.xyxy, img_w, img_h, expand_top_ratio=0.14)
        try:
            H, inv_H = compute_bench_homography(corners, length_cm, DEFAULT_BENCH_DEPTH_CM)
        except Exception:
            continue

        bench_zones.append(
            BenchZone(
                id=bid,
                corners=corners,
                length_cm=length_cm,
                capacity=cap,
                depth_cm=DEFAULT_BENCH_DEPTH_CM,
                homography=H,
                inv_homography=inv_H,
            )
        )
        bench_kind_map[bid] = sb.kind
        bench_boxes[bid] = sb

    # Assign each seat/bench to its nearest dining table (if within reasonable proximity)
    table_zones: list[TableZone] = []
    table_to_benches: dict[int, list[str]] = {i: [] for i in range(len(tables))}
    assigned_benches: set[str] = set()

    for bz in bench_zones:
        sb = bench_boxes[bz.id]
        scx, scy = sb.center
        best_t_idx: int | None = None
        best_dist = float("inf")
        for tidx, tb in enumerate(tables):
            tcx, tcy = tb.center
            dist = float(np.hypot(scx - tcx, scy - tcy))
            max_reach = 0.85 * max(tb.width, tb.height) + 0.55 * max(sb.width, sb.height)
            if dist <= max_reach and dist < best_dist:
                best_dist = dist
                best_t_idx = tidx
        if best_t_idx is not None:
            table_to_benches[best_t_idx].append(bz.id)
            assigned_benches.add(bz.id)

    t_counter = 0
    for tidx, tb in enumerate(tables):
        linked = table_to_benches[tidx]
        # If a dining table has no detected chairs/benches around it (e.g. tucked under or occluded),
        # synthesize a seating zone covering the table's seating band so it still evaluates occupancy!
        if not linked:
            bench_idx += 1
            bid = f"B{bench_idx}"
            cap = _estimate_bench_capacity(
                RawFurnitureBox("bench", tb.confidence, tb.xyxy),
                img_w,
                person_detections,
            )
            length_cm = float(cap * max(35.0, seat_width_cm))
            corners = _rect_corners(tb.xyxy, img_w, img_h, expand_top_ratio=0.18)
            try:
                H, inv_H = compute_bench_homography(corners, length_cm, DEFAULT_BENCH_DEPTH_CM)
                bench_zones.append(
                    BenchZone(
                        id=bid,
                        corners=corners,
                        length_cm=length_cm,
                        capacity=cap,
                        depth_cm=DEFAULT_BENCH_DEPTH_CM,
                        homography=H,
                        inv_homography=inv_H,
                    )
                )
                bench_kind_map[bid] = "bench"
                linked = [bid]
                assigned_benches.add(bid)
            except Exception:
                continue

        t_counter += 1
        poly = _rect_corners(tb.xyxy, img_w, img_h, expand_top_ratio=0.05)
        table_zones.append(TableZone(id=f"T{t_counter}", polygon=poly, benches=linked))

    # Any remaining benches/chairs not near a detected dining table form their own TableZone
    # so tableware / Needs Cleaning & right-panel grouping work cleanly.
    for bz in bench_zones:
        if bz.id in assigned_benches:
            continue
        t_counter += 1
        sb = bench_boxes[bz.id]
        # Slightly expand tabletop check region above the bench
        poly = _rect_corners(sb.xyxy, img_w, img_h, expand_top_ratio=0.22)
        table_zones.append(TableZone(id=f"T{t_counter}", polygon=poly, benches=[bz.id]))

    warnings_list: list[str] = []
    if not bench_zones:
        warnings_list.append(
            "Auto-Detect tidak menemukan kursi/bangku/meja standar pada frame ini "
            "(mis. area lesehan tanpa kursi). Deteksi person/belonging/tableware tetap berjalan."
        )

    zone_cfg = ZoneConfig(
        camera_id=camera_id,
        image_size=(img_w, img_h),
        original_image_size=(img_w, img_h),
        benches=bench_zones,
        tables=table_zones,
        warnings=warnings_list,
    )
    return zone_cfg, bench_kind_map


def is_static_camera_sequence(frames_bgr: Sequence[np.ndarray]) -> bool:
    """Quickly decide whether sampled video frames come from a static vs moving camera."""
    if len(frames_bgr) < 2:
        return True
    thumbs = [
        cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        for f in frames_bgr[:6]
    ]
    base = thumbs[0].astype(np.float32)
    diffs = [float(np.mean(np.abs(t.astype(np.float32) - base))) for t in thumbs[1:]]
    # Static CCTV with people walking usually has global mean abs diff < 18-22;
    # handheld panning/walking shifts the entire background (> 26).
    return float(np.median(diffs)) < 24.0


class AutoZoneDetector:
    """Thread-safe COCO furniture detector that generates zero-config zones."""

    def __init__(self, weights_path: str | Path, device: str = "cpu") -> None:
        self.weights_path = Path(weights_path)
        self.device = device
        self._model = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from ultralytics import YOLO

        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        # If models/yolo11s.pt exists locally, load it; otherwise Ultralytics auto-downloads it.
        target = str(self.weights_path) if self.weights_path.exists() else "yolo11s.pt"
        self._model = YOLO(target)

    def detect_furniture(
        self,
        frame_bgr: np.ndarray,
        conf: float = 0.25,
        imgsz: int = 640,
    ) -> list[RawFurnitureBox]:
        """Run COCO furniture detection on a single BGR frame."""
        with self._lock:
            self._ensure_loaded()
            assert self._model is not None
            results = self._model.predict(
                source=frame_bgr,
                classes=list(FURNITURE_CLASS_IDS),
                conf=float(conf),
                iou=0.50,
                imgsz=int(imgsz),
                device=self.device,
                verbose=False,
            )

        out: list[RawFurnitureBox] = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return out

        boxes = results[0].boxes
        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)

        for xyxy, score, cid in zip(xyxy_arr, conf_arr, cls_arr):
            if cid == COCO_CHAIR_ID:
                kind = "chair"
            elif cid in (COCO_BENCH_ID, COCO_COUCH_ID):
                kind = "bench"
            elif cid == COCO_TABLE_ID:
                kind = "table"
            else:
                continue
            out.append(
                RawFurnitureBox(
                    kind=kind,
                    confidence=float(score),
                    xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                )
            )
        return out

    def build_zones_for_image(
        self,
        frame_bgr: np.ndarray,
        seat_width_cm: float = 50.0,
        person_detections: Sequence[Detection] | None = None,
        conf: float = 0.25,
        imgsz: int = 640,
    ) -> tuple[ZoneConfig, dict[str, str]]:
        h, w = frame_bgr.shape[:2]
        raw = self.detect_furniture(frame_bgr, conf=conf, imgsz=imgsz)
        return build_auto_zone_config(
            furniture_boxes=raw,
            image_size=(w, h),
            seat_width_cm=seat_width_cm,
            person_detections=person_detections,
            camera_id="auto_detected",
        )

    def build_consensus_zones_for_frames(
        self,
        frames_bgr: Sequence[np.ndarray],
        seat_width_cm: float = 50.0,
        person_detections: Sequence[Detection] | None = None,
        conf: float = 0.28,
        imgsz: int = 640,
    ) -> tuple[ZoneConfig, dict[str, str]]:
        """Aggregate furniture detections across up to 4 frames for static cameras."""
        if not frames_bgr:
            raise ValueError("frames_bgr cannot be empty")
        h, w = frames_bgr[0].shape[:2]
        sample_count = min(4, len(frames_bgr))
        idxs = sorted({int(round(i)) for i in np.linspace(0, len(frames_bgr) - 1, sample_count)})
        pooled: list[RawFurnitureBox] = []
        for idx in idxs:
            pooled.extend(self.detect_furniture(frames_bgr[idx], conf=conf, imgsz=imgsz))

        return build_auto_zone_config(
            furniture_boxes=pooled,
            image_size=(w, h),
            seat_width_cm=seat_width_cm,
            person_detections=person_detections,
            camera_id="auto_detected_static",
        )
