"""Extract frames from canteen videos at fixed intervals with optional near-duplicate removal."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _downscale_gray(frame: np.ndarray, size: tuple[int, int] = (64, 36)) -> np.ndarray:
    """Convert a BGR frame to a small float32 grayscale thumbnail for fast comparison."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return small.astype(np.float32)


def extract_frames(
    video_path: str | Path,
    out_dir: str | Path,
    every_seconds: float = 3.0,
    dedupe: bool = False,
    dedupe_threshold: float = 4.0,
    jpg_quality: int = 95,
    prefix: str = "",
) -> dict[str, int]:
    """Extract frames from a video every ``every_seconds`` seconds.

    Args:
        video_path: Path to the input video file.
        out_dir: Directory where extracted ``.jpg`` frames will be written.
        every_seconds: Sampling interval in seconds (> 0).
        dedupe: If True, drop frames whose mean absolute grayscale difference
            from the previously kept frame is below ``dedupe_threshold``.
        dedupe_threshold: Mean absolute pixel intensity difference (0–255) threshold.
        jpg_quality: JPEG compression quality (1–100).

    Returns:
        Dictionary with counts: ``total_frames``, ``sampled``, ``kept``, ``dropped_duplicates``.
    """
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video file not found: {src}")
    if every_seconds <= 0:
        raise ValueError("every_seconds must be strictly positive.")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {src}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0 or not np.isfinite(fps):
        fps = 30.0
    step = max(1, int(round(fps * every_seconds)))

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = 0
    sampled = 0
    kept = 0
    dropped = 0
    last_kept_thumb: np.ndarray | None = None

    def _process_sampled_frame(frame: np.ndarray) -> None:
        nonlocal sampled, kept, dropped, last_kept_thumb
        sampled += 1
        if dedupe:
            thumb = _downscale_gray(frame)
            if last_kept_thumb is not None:
                mad = float(np.mean(np.abs(thumb - last_kept_thumb)))
                if mad < dedupe_threshold:
                    dropped += 1
                    return
            last_kept_thumb = thumb

        kept += 1
        fname = f"{prefix}_{kept:06d}.jpg" if prefix else f"{kept:06d}.jpg"
        out_file = dest / fname
        cv2.imwrite(str(out_file), frame, [cv2.IMWRITE_JPEG_QUALITY, int(jpg_quality)])

    try:
        if frame_count > 0:
            total_frames = frame_count
            for target_idx in range(0, frame_count, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                _process_sampled_frame(frame)
        else:
            while True:
                if total_frames % step == 0:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    _process_sampled_frame(frame)
                else:
                    if not cap.grab():
                        break
                total_frames += 1
    finally:
        cap.release()

    return {
        "total_frames": total_frames,
        "sampled": sampled,
        "kept": kept,
        "dropped_duplicates": dropped,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Extract frames from a canteen recording with optional near-duplicate removal."
    )
    parser.add_argument("--video", type=Path, required=True, help="Path to input video file.")
    parser.add_argument("--out", type=Path, required=True, help="Output folder for extracted frames.")
    parser.add_argument(
        "--every",
        type=float,
        default=3.0,
        help="Sampling interval in seconds (default: 3.0).",
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="Drop near-duplicate frames using downscaled grayscale mean absolute difference.",
    )
    parser.add_argument(
        "--dedupe-threshold",
        type=float,
        default=4.0,
        help="Mean absolute difference threshold (0-255) for near-duplicate removal (default: 4.0).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="",
        help="Optional filename prefix (e.g. session01 -> session01_000001.jpg).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for frame extraction."""
    parser = build_parser()
    args = parser.parse_args(argv)

    stats = extract_frames(
        video_path=args.video,
        out_dir=args.out,
        every_seconds=args.every,
        dedupe=args.dedupe,
        dedupe_threshold=args.dedupe_threshold,
        prefix=args.prefix,
    )
    print(
        f"Done extracting '{args.video}' -> '{args.out}': "
        f"read {stats['total_frames']} frames, sampled {stats['sampled']}, "
        f"kept {stats['kept']}, dropped {stats['dropped_duplicates']} near-duplicates."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
