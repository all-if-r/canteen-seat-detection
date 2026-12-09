"""Ultralytics YOLO11 detector wrapper with COCO fallback mapping."""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.seat_logic import Detection

CANTEEN_CLASSES: tuple[str, ...] = (
    "person",
    "bag",
    "helmet",
    "jacket",
    "laptop",
    "tableware",
)

COCO_TO_CANTEEN_MAP: dict[str, str] = {
    "person": "person",
    "backpack": "bag",
    "handbag": "bag",
    "suitcase": "bag",
    "laptop": "laptop",
    "cup": "tableware",
    "bowl": "tableware",
    "bottle": "tableware",
    "wine glass": "tableware",
}

DEFAULT_CONFIG_PATH = Path("configs/app.yaml")


def load_app_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load application settings from ``configs/app.yaml`` with safe defaults."""
    defaults: dict[str, Any] = {
        "weights": "models/best.pt",
        "conf_threshold": 0.35,
        "iou_threshold": 0.5,
        "imgsz": 960,
        "seat_width_cm": 50,
        "min_item_width_cm": 25,
        "method": "gap",
        "smoothing_seconds": 3,
        "reservation_classes": ["bag", "helmet", "jacket", "laptop"],
        "cleaning_classes": ["tableware"],
        "max_upload_mb": 200,
    }
    cfg_path = Path(path)
    if not cfg_path.exists():
        return defaults
    loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if isinstance(loaded, dict):
        defaults.update(loaded)
    return defaults


class SeatDetector:
    """Wrapper around Ultralytics YOLO11 for canteen person and belonging detection.

    If the configured fine-tuned weights file (e.g. ``models/best.pt``) does not
    exist on disk, automatically falls back to pretrained ``yolo11s.pt`` and maps
    relevant COCO classes to the project's class taxonomy.
    """

    def __init__(
        self,
        weights: str | Path = "models/best.pt",
        fallback_weights: str = "yolo11s.pt",
        conf: float = 0.35,
        iou: float = 0.5,
        imgsz: int = 960,
        device: str | None = None,
    ) -> None:
        from ultralytics import YOLO

        self.requested_weights = str(weights)
        self.fallback_weights = fallback_weights
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = device
        self.is_fallback: bool = False
        self.is_coco_model: bool = False
        self.warning_message: str | None = None
        self.last_inference_ms: float = 0.0

        weights_path = Path(weights)
        is_hub_pretrained = weights_path.parent == Path(".") and weights_path.name.startswith("yolo")

        if weights_path.exists():
            resolved = str(weights_path)
        elif is_hub_pretrained:
            local_in_models = Path("models") / weights_path.name
            if local_in_models.exists():
                resolved = str(local_in_models)
            else:
                Path("models").mkdir(parents=True, exist_ok=True)
                resolved = str(local_in_models)
        else:
            fallback_path = Path(fallback_weights)
            if fallback_path.exists():
                resolved = str(fallback_path)
            else:
                Path("models").mkdir(parents=True, exist_ok=True)
                resolved = str(Path("models") / fallback_path.name)
            self.is_fallback = True
            self.warning_message = (
                f"Fine-tuned weights not found at '{weights_path}'. Falling back to pretrained "
                f"'{fallback_weights}' (COCO classes only: helmet and jacket detection are unavailable)."
            )
            warnings.warn(self.warning_message, UserWarning, stacklevel=2)

        self.active_weights = resolved
        self.model = YOLO(resolved)

        # Detect whether the loaded model uses COCO labels so we apply remapping consistently
        model_names = {str(v).lower() for v in self.model.names.values()}
        if "helmet" not in model_names and "jacket" not in model_names and "backpack" in model_names:
            self.is_coco_model = True
            if self.warning_message is None:
                self.warning_message = (
                    f"Using COCO-pretrained model '{resolved}'. "
                    "Helmet and jacket classes are unavailable in COCO fallback mode."
                )

    def _map_class_name(self, raw_name: str) -> str | None:
        """Map raw model class name to the canteen taxonomy, or None to ignore."""
        lower = raw_name.strip().lower()
        if self.is_coco_model:
            return COCO_TO_CANTEEN_MAP.get(lower)
        if lower in CANTEEN_CLASSES:
            return lower
        return COCO_TO_CANTEEN_MAP.get(lower)

    def predict(
        self,
        image: np.ndarray,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
    ) -> tuple[list[Detection], float]:
        """Run object detection on a BGR OpenCV image.

        Args:
            image: Input image as a NumPy BGR array ``(H, W, 3)``.
            conf: Optional confidence threshold override.
            iou: Optional NMS IoU threshold override.
            imgsz: Optional inference image size override.

        Returns:
            Tuple ``(detections, inference_ms)``.
        """
        use_conf = self.conf if conf is None else float(conf)
        use_iou = self.iou if iou is None else float(iou)
        use_imgsz = self.imgsz if imgsz is None else int(imgsz)

        kwargs: dict[str, Any] = {
            "conf": use_conf,
            "iou": use_iou,
            "imgsz": use_imgsz,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device

        t0 = time.perf_counter()
        results = self.model.predict(source=image, **kwargs)
        inference_ms = (time.perf_counter() - t0) * 1000.0
        self.last_inference_ms = inference_ms

        detections: list[Detection] = []
        if not results:
            return detections, inference_ms

        res = results[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return detections, inference_ms

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        names = res.names or self.model.names

        for xyxy, score, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            raw_name = str(names.get(int(cls_id), cls_id)) if isinstance(names, dict) else str(names[int(cls_id)])
            mapped = self._map_class_name(raw_name)
            if mapped is None:
                continue
            detections.append(
                Detection(
                    class_name=mapped,
                    confidence=float(score),
                    xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                )
            )

        return detections, inference_ms
