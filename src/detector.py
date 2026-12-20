"""Unified object detector wrapper supporting YOLO11/YOLO11-P2, RT-DETR, and Faster R-CNN."""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

from src.seat_logic import Detection

CANTEEN_CLASSES: tuple[str, ...] = (
    "person",
    "belonging",
    "tableware",
)

COCO_TO_CANTEEN_MAP: dict[str, str] = {
    "person": "person",
    "backpack": "belonging",
    "handbag": "belonging",
    "suitcase": "belonging",
    "laptop": "belonging",
    "book": "belonging",
    "umbrella": "belonging",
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
        "reservation_classes": ["belonging"],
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


def _build_fasterrcnn_model(num_classes: int, pretrained_backbone: bool = False) -> torch.nn.Module:
    """Build a Faster R-CNN ResNet50-FPN v2 model with a custom number of classes (including background)."""
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_resnet50_fpn_v2,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained_backbone else None
    model = fasterrcnn_resnet50_fpn_v2(weights=weights)
    if num_classes != 91:
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


class SeatDetector:
    """Unified detector supporting three object-detection paradigms:

    - **One-Stage CNN:** YOLO11s and modified YOLO11s-P2 (`.pt` via Ultralytics ``YOLO``)
    - **Vision Transformer (End-to-End):** RT-DETR-L (`rtdetr*.pt` via Ultralytics ``RTDETR``)
    - **Two-Stage CNN:** Faster R-CNN ResNet50-FPN v2 (`.pth` via ``torchvision``)

    If the configured fine-tuned weights file (e.g. ``models/best.pt``) does not
    exist on disk, automatically falls back to pretrained ``yolo11s.pt`` and maps
    relevant COCO classes to the 3-class canteen taxonomy (``person``, ``belonging``, ``tableware``).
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
        self.requested_weights = str(weights)
        self.fallback_weights = fallback_weights
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = device
        self.backend: str = "yolo"  # "yolo" | "rtdetr" | "fasterrcnn"
        self.is_fallback: bool = False
        self.is_coco_model: bool = False
        self.warning_message: str | None = None
        self.last_inference_ms: float = 0.0
        self.class_names: dict[int, str] = {}
        self.model: Any = None
        self._torch_device: torch.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        weights_str = str(weights)
        weights_path = Path(weights)
        name_lower = weights_path.name.lower()

        if weights_str.lower() in ("fasterrcnn", "fasterrcnn_resnet50_fpn_v2") or weights_path.suffix.lower() == ".pth":
            self._init_fasterrcnn(weights_path)
            return

        is_hub_pretrained = weights_path.parent == Path(".") and (
            name_lower.startswith("yolo") or name_lower.startswith("rtdetr")
        )

        if weights_path.exists():
            resolved = str(weights_path)
        elif is_hub_pretrained:
            local_in_models = Path("models") / weights_path.name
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
                f"'{fallback_weights}' (COCO classes mapped to person, belonging, tableware; "
                "items not in COCO such as draped jackets will not be detected in fallback mode)."
            )
            warnings.warn(self.warning_message, UserWarning, stacklevel=2)

        self.active_weights = resolved
        if "rtdetr" in Path(resolved).name.lower():
            from ultralytics import RTDETR

            self.backend = "rtdetr"
            self.model = RTDETR(resolved)
        else:
            from ultralytics import YOLO

            self.backend = "yolo"
            self.model = YOLO(resolved)

        self.class_names = {int(k): str(v) for k, v in self.model.names.items()}
        model_names = {v.lower() for v in self.class_names.values()}
        if "belonging" not in model_names and "backpack" in model_names:
            self.is_coco_model = True
            if self.warning_message is None:
                self.warning_message = (
                    f"Using COCO-pretrained model '{resolved}'. "
                    "COCO classes are remapped to person, belonging, and tableware "
                    "(non-COCO items like draped jackets require fine-tuning)."
                )

    def _init_fasterrcnn(self, weights_path: Path) -> None:
        """Load a fine-tuned Faster R-CNN ``.pth`` checkpoint or pretrained COCO Faster R-CNN."""
        self.backend = "fasterrcnn"
        if weights_path.exists():
            ckpt = torch.load(str(weights_path), map_location=self._torch_device, weights_only=False)
            names_list = ckpt.get("class_names", list(CANTEEN_CLASSES))
            self.class_names = {idx + 1: str(name) for idx, name in enumerate(names_list)}
            model = _build_fasterrcnn_model(num_classes=len(names_list) + 1, pretrained_backbone=False)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(self._torch_device).eval()
            self.model = model
            self.active_weights = str(weights_path)
            self.is_coco_model = False
        else:
            from torchvision.models.detection import (
                FasterRCNN_ResNet50_FPN_V2_Weights,
                fasterrcnn_resnet50_fpn_v2,
            )

            coco_weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            categories = list(coco_weights.meta["categories"])
            self.class_names = {idx: name for idx, name in enumerate(categories)}
            self.model = fasterrcnn_resnet50_fpn_v2(weights=coco_weights).to(self._torch_device).eval()
            self.active_weights = "fasterrcnn_resnet50_fpn_v2 (COCO)"
            self.is_coco_model = True
            self.is_fallback = True
            self.warning_message = (
                f"Faster R-CNN checkpoint not found at '{weights_path}'. "
                "Using COCO-pretrained Faster R-CNN ResNet50-FPN v2 (remapped to person, belonging, tableware)."
            )
            warnings.warn(self.warning_message, UserWarning, stacklevel=2)

    def _map_class_name(self, raw_name: str) -> str | None:
        """Map raw model class name to the 3-class canteen taxonomy, or None to ignore."""
        lower = raw_name.strip().lower()
        if self.is_coco_model:
            return COCO_TO_CANTEEN_MAP.get(lower)
        if lower in CANTEEN_CLASSES:
            return lower
        if lower in ("bag", "helmet", "jacket", "laptop"):
            return "belonging"
        return COCO_TO_CANTEEN_MAP.get(lower)

    def _predict_fasterrcnn(self, image: np.ndarray, conf: float) -> tuple[list[Detection], float]:
        """Run Faster R-CNN inference on a BGR image."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(self._torch_device)

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.model([tensor])
        inference_ms = (time.perf_counter() - t0) * 1000.0
        self.last_inference_ms = inference_ms

        detections: list[Detection] = []
        if not outputs:
            return detections, inference_ms

        out = outputs[0]
        boxes = out["boxes"].detach().cpu().numpy()
        scores = out["scores"].detach().cpu().numpy()
        labels = out["labels"].detach().cpu().numpy().astype(int)

        for xyxy, score, cls_id in zip(boxes, scores, labels):
            if float(score) < conf:
                continue
            raw_name = self.class_names.get(int(cls_id), "")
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
            iou: Optional NMS IoU threshold override (used by YOLO).
            imgsz: Optional inference image size override (used by YOLO/RT-DETR).

        Returns:
            Tuple ``(detections, inference_ms)``.
        """
        use_conf = self.conf if conf is None else float(conf)
        if self.backend == "fasterrcnn":
            return self._predict_fasterrcnn(image, conf=use_conf)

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
            raw_name = (
                str(names.get(int(cls_id), cls_id)) if isinstance(names, dict) else str(names[int(cls_id)])
            )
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
