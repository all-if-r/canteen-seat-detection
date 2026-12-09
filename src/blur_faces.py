"""Privacy helper: blur the head region (~top 25%) of every detected person in images."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detector import SeatDetector, load_app_config

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def blur_heads_in_image(
    image: np.ndarray,
    detector: SeatDetector,
    head_ratio: float = 0.25,
    conf: float | None = None,
) -> tuple[np.ndarray, int]:
    """Detect persons in ``image`` and Gaussian-blur the top ``head_ratio`` of each person box.

    Args:
        image: Input BGR image.
        detector: Initialized ``SeatDetector``.
        head_ratio: Fraction of the top of each person box to blur (default 0.25).
        conf: Optional confidence threshold override.

    Returns:
        Tuple ``(blurred_image, num_heads_blurred)``.
    """
    output = image.copy()
    h, w = output.shape[:2]
    detections, _ = detector.predict(output, conf=conf)
    blurred_count = 0

    for det in detections:
        if det.class_name != "person":
            continue
        x1, y1, x2, y2 = det.xyxy
        bx1 = max(0, int(round(x1)))
        by1 = max(0, int(round(y1)))
        bx2 = min(w, int(round(x2)))
        by2 = min(h, int(round(y1 + (y2 - y1) * head_ratio)))

        if bx2 <= bx1 or by2 <= by1:
            continue

        roi = output[by1:by2, bx1:bx2]
        roi_h, roi_w = roi.shape[:2]
        k = max(15, int(round(min(roi_h, roi_w) * 0.6)))
        if k % 2 == 0:
            k += 1
        output[by1:by2, bx1:bx2] = cv2.GaussianBlur(roi, (k, k), 0)
        blurred_count += 1

    return output, blurred_count


def blur_folder(
    input_path: str | Path,
    output_path: str | Path,
    weights: str | Path | None = None,
    conf: float = 0.25,
    head_ratio: float = 0.25,
) -> dict[str, int]:
    """Blur heads across a single image or a folder of images."""
    src = Path(input_path)
    dst = Path(output_path)
    if not src.exists():
        raise FileNotFoundError(f"Input path not found: {src}")

    cfg = load_app_config()
    resolved_weights = weights if weights is not None else cfg["weights"]
    detector = SeatDetector(weights=resolved_weights, conf=conf, imgsz=int(cfg["imgsz"]))

    if src.is_file():
        images = [src]
        single_file_out = dst.suffix.lower() in IMAGE_EXTENSIONS
        if not single_file_out:
            dst.mkdir(parents=True, exist_ok=True)
    else:
        images = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        dst.mkdir(parents=True, exist_ok=True)
        single_file_out = False

    processed = 0
    total_heads = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] Skipping unreadable image: {img_path}")
            continue
        blurred, count = blur_heads_in_image(img, detector, head_ratio=head_ratio, conf=conf)
        out_file = dst if single_file_out else dst / img_path.name
        out_file.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_file), blurred)
        processed += 1
        total_heads += count

    return {"images_processed": processed, "heads_blurred": total_heads}


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Blur the top ~25% (head region) of detected people for privacy before sharing images."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input image or folder of images.")
    parser.add_argument("--output", type=Path, required=True, help="Output image or folder.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional YOLO weights path (defaults to configs/app.yaml, falling back to yolo11s.pt).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Person detection confidence threshold (default: 0.25 for higher privacy recall).",
    )
    parser.add_argument(
        "--head-ratio",
        type=float,
        default=0.25,
        help="Fraction of person box height from the top to blur (default: 0.25).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for privacy head blurring."""
    parser = build_parser()
    args = parser.parse_args(argv)
    stats = blur_folder(
        input_path=args.input,
        output_path=args.output,
        weights=args.weights,
        conf=args.conf,
        head_ratio=args.head_ratio,
    )
    print(
        f"Processed {stats['images_processed']} image(s), "
        f"blurred {stats['heads_blurred']} head region(s) -> '{args.output}'."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
