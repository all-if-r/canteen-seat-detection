"""Two-level evaluation pipeline: detection metrics + seat-availability metrics & plots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detector import CANTEEN_CLASSES, SeatDetector, load_app_config
from src.seat_logic import Detection, VALID_METHODS, evaluate_frame_seats
from src.visualize import draw_annotations
from src.zones import load_zones

STATUS_LABELS: tuple[str, ...] = ("free", "occupied", "reserved")
IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _resolve_split_dirs(data_yaml: Path, split: str = "test") -> tuple[Path | None, Path | None]:
    """Resolve image and label directories from a YOLO ``data.yaml`` file."""
    if not data_yaml.exists():
        return None, None
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    base = Path(cfg.get("path", "."))
    if not base.is_absolute():
        candidate_from_cwd = Path.cwd() / base
        candidate_from_yaml = data_yaml.parent / base
        base = candidate_from_cwd if candidate_from_cwd.exists() else candidate_from_yaml

    rel_split = cfg.get(split)
    if not rel_split:
        return None, None
    img_dir = Path(rel_split)
    if not img_dir.is_absolute():
        img_dir = base / img_dir

    # Standard YOLO layout: images/<split> -> labels/<split>
    parts = list(img_dir.parts)
    lbl_dir: Path | None = None
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            lbl_parts = list(parts)
            lbl_parts[idx] = "labels"
            lbl_dir = Path(*lbl_parts)
            break
    if lbl_dir is None:
        lbl_dir = img_dir.parent / "labels"
    return img_dir, lbl_dir


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between ``(N, 4)`` and ``(M, 4)`` xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xa1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    ya1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xa2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    ya2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute continuous precision-recall area under curve (COCO/VOC-style AP)."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0.0, 1.0, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def _evaluate_coco_mapped_detection(
    detector: SeatDetector,
    img_dir: Path,
    lbl_dir: Path,
    conf: float,
    iou: float,
    imgsz: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a COCO-fallback detector against 6-class YOLO labels for fair E1 comparison."""
    image_files = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    gt_by_class: dict[str, dict[str, np.ndarray]] = {c: {} for c in CANTEEN_CLASSES}
    preds_by_class: dict[str, list[tuple[str, float, tuple[float, float, float, float]]]] = {
        c: [] for c in CANTEEN_CLASSES
    }
    latencies: list[float] = []

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        dets, ms = detector.predict(img, conf=min(conf, 0.05), iou=iou, imgsz=imgsz)
        latencies.append(ms)
        for d in dets:
            if d.class_name in preds_by_class:
                preds_by_class[d.class_name].append((img_path.name, d.confidence, d.xyxy))

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        per_cls_boxes: dict[str, list[list[float]]] = {c: [] for c in CANTEEN_CLASSES}
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_idx = int(float(parts[0]))
                if 0 <= cls_idx < len(CANTEEN_CLASSES):
                    xc, yc, bw, bh = (float(x) for x in parts[1:5])
                    x1 = (xc - bw / 2.0) * w
                    y1 = (yc - bh / 2.0) * h
                    x2 = (xc + bw / 2.0) * w
                    y2 = (yc + bh / 2.0) * h
                    per_cls_boxes[CANTEEN_CLASSES[cls_idx]].append([x1, y1, x2, y2])
        for c in CANTEEN_CLASSES:
            if per_cls_boxes[c]:
                gt_by_class[c][img_path.name] = np.asarray(per_cls_boxes[c], dtype=np.float32)

    iou_thresholds = np.linspace(0.5, 0.95, 10)
    per_class_rows: list[dict[str, Any]] = []

    for cls_name in CANTEEN_CLASSES:
        gt_map = gt_by_class[cls_name]
        n_gt = sum(len(b) for b in gt_map.values())
        preds = sorted(preds_by_class[cls_name], key=lambda item: item[1], reverse=True)

        if n_gt == 0:
            per_class_rows.append(
                {
                    "weights": detector.requested_weights,
                    "class": cls_name,
                    "ap50": np.nan,
                    "ap50_95": np.nan,
                    "precision": np.nan,
                    "recall": np.nan,
                }
            )
            continue

        aps: list[float] = []
        prec50 = 0.0
        rec50 = 0.0
        for thr in iou_thresholds:
            matched: dict[str, np.ndarray] = {k: np.zeros(len(v), dtype=bool) for k, v in gt_map.items()}
            tp = np.zeros(len(preds), dtype=np.float32)
            fp = np.zeros(len(preds), dtype=np.float32)
            for idx, (img_name, _score, box) in enumerate(preds):
                gt_boxes = gt_map.get(img_name)
                if gt_boxes is None or len(gt_boxes) == 0:
                    fp[idx] = 1.0
                    continue
                ious = _box_iou_matrix(np.asarray([box], dtype=np.float32), gt_boxes)[0]
                best_j = int(np.argmax(ious))
                if ious[best_j] >= thr and not matched[img_name][best_j]:
                    matched[img_name][best_j] = True
                    tp[idx] = 1.0
                else:
                    fp[idx] = 1.0
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            rec = tp_cum / max(1, n_gt)
            prec = tp_cum / np.maximum(1e-9, tp_cum + fp_cum)
            aps.append(_compute_ap(rec, prec))
            if abs(thr - 0.5) < 1e-6:
                conf_mask = [p[1] >= conf for p in preds]
                tp_at_conf = float(np.sum(tp[conf_mask])) if preds else 0.0
                n_pred_conf = int(sum(conf_mask))
                prec50 = tp_at_conf / n_pred_conf if n_pred_conf > 0 else 0.0
                rec50 = tp_at_conf / n_gt

        per_class_rows.append(
            {
                "weights": detector.requested_weights,
                "class": cls_name,
                "ap50": float(aps[0]),
                "ap50_95": float(np.mean(aps)),
                "precision": float(prec50),
                "recall": float(rec50),
            }
        )

    valid_ap50 = [r["ap50"] for r in per_class_rows if not np.isnan(r["ap50"])]
    valid_ap95 = [r["ap50_95"] for r in per_class_rows if not np.isnan(r["ap50_95"])]
    valid_p = [r["precision"] for r in per_class_rows if not np.isnan(r["precision"])]
    valid_r = [r["recall"] for r in per_class_rows if not np.isnan(r["recall"])]
    avg_ms = float(np.mean(latencies)) if latencies else 0.0

    summary = {
        "weights": detector.requested_weights,
        "active_weights": detector.active_weights,
        "is_coco_fallback": detector.is_coco_model,
        "mAP50": float(np.mean(valid_ap50)) if valid_ap50 else np.nan,
        "mAP50_95": float(np.mean(valid_ap95)) if valid_ap95 else np.nan,
        "precision": float(np.mean(valid_p)) if valid_p else np.nan,
        "recall": float(np.mean(valid_r)) if valid_r else np.nan,
        "ms_per_frame": avg_ms,
        "fps": (1000.0 / avg_ms) if avg_ms > 0 else 0.0,
    }
    return summary, per_class_rows


def evaluate_detection(
    detector: SeatDetector,
    data_yaml: str | Path,
    split: str = "test",
    conf: float = 0.35,
    iou: float = 0.5,
    imgsz: int = 960,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Run model-level detection evaluation on the test split defined in ``data_yaml``."""
    yaml_path = Path(data_yaml)
    img_dir, lbl_dir = _resolve_split_dirs(yaml_path, split=split)
    if img_dir is None or not img_dir.exists():
        print(
            f"[WARN] Test split directory not found for '{yaml_path}' (resolved: {img_dir}). "
            "Skipping detection mAP evaluation."
        )
        return None, []

    if detector.is_coco_model or detector.backend == "fasterrcnn":
        assert lbl_dir is not None
        return _evaluate_coco_mapped_detection(detector, img_dir, lbl_dir, conf=conf, iou=iou, imgsz=imgsz)

    use_imgsz = 640 if detector.backend == "rtdetr" and imgsz > 640 else imgsz
    metrics = detector.model.val(
        data=str(yaml_path),
        split=split,
        imgsz=use_imgsz,
        iou=iou,
        verbose=False,
        plots=False,
    )
    box = metrics.box
    speed = getattr(metrics, "speed", {}) or {}
    ms_per_frame = float(
        speed.get("preprocess", 0.0) + speed.get("inference", 0.0) + speed.get("postprocess", 0.0)
    )

    summary = {
        "weights": detector.requested_weights,
        "active_weights": detector.active_weights,
        "is_coco_fallback": False,
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "ms_per_frame": ms_per_frame,
        "fps": (1000.0 / ms_per_frame) if ms_per_frame > 0 else 0.0,
    }

    per_class_rows: list[dict[str, Any]] = []
    ap_class_indices = list(getattr(box, "ap_class_index", range(len(CANTEEN_CLASSES))))
    names = detector.model.names
    for pos, cls_idx in enumerate(ap_class_indices):
        cls_name = str(names.get(int(cls_idx), cls_idx)) if isinstance(names, dict) else str(names[int(cls_idx)])
        per_class_rows.append(
            {
                "weights": detector.requested_weights,
                "class": cls_name,
                "ap50": float(box.ap50[pos]),
                "ap50_95": float(box.ap[pos]),
                "precision": float(box.p[pos]),
                "recall": float(box.r[pos]),
            }
        )
    return summary, per_class_rows


def _gt_status_from_counts(free: int, occupied: int, reserved: int) -> str:
    """Derive a bench's ground-truth primary status from hand-counted seat columns."""
    if occupied > 0:
        return "occupied"
    if reserved > 0:
        return "reserved"
    return "free"


def _find_image_path(image_name: str, search_dirs: Sequence[Path]) -> Path | None:
    """Locate an image referenced in ``test_counts.csv`` across candidate directories."""
    direct = Path(image_name)
    if direct.exists():
        return direct
    for folder in search_dirs:
        if not folder or not folder.exists():
            continue
        candidate = folder / image_name
        if candidate.exists():
            return candidate
    return None


def evaluate_seat_availability(
    detector: SeatDetector,
    zones_path: str | Path,
    seat_gt_csv: str | Path,
    search_dirs: Sequence[Path],
    out_dir: Path,
    conf: float = 0.35,
    iou: float = 0.5,
    imgsz: int = 960,
    seat_width_cm: float = 50.0,
    min_item_width_cm: float = 25.0,
    reservation_classes: Sequence[str] = ("belonging",),
    cleaning_classes: Sequence[str] = ("tableware",),
    save_worst_k: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate gap, slot, and capacity seat-counting methods against hand-counted ground truth."""
    gt_path = Path(seat_gt_csv)
    if not gt_path.exists():
        print(f"[WARN] Seat ground-truth CSV not found: '{gt_path}'. Skipping seat-level evaluation.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    gt_df = pd.read_csv(gt_path)
    required_cols = {"image", "bench_id", "free", "occupied", "reserved"}
    missing = required_cols - set(gt_df.columns)
    if missing:
        raise ValueError(f"Seat ground-truth CSV '{gt_path}' is missing required columns: {sorted(missing)}")

    base_zones = load_zones(zones_path, strict=False)
    image_groups = list(gt_df.groupby("image", sort=True))

    per_bench_rows: list[dict[str, Any]] = []
    worst_candidates: list[tuple[float, str, np.ndarray, list[Detection], Any, Any]] = []
    latencies: list[float] = []

    for image_name, group in image_groups:
        img_path = _find_image_path(str(image_name), search_dirs)
        if img_path is None:
            print(f"[WARN] Test image '{image_name}' not found in search directories; skipping.")
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] Unreadable test image '{img_path}'; skipping.")
            continue

        h, w = img.shape[:2]
        scaled_zones = load_zones(zones_path, image_size=(w, h), strict=False) if (w, h) != base_zones.image_size else base_zones
        detections, ms = detector.predict(img, conf=conf, iou=iou, imgsz=imgsz)
        latencies.append(ms)

        results_by_method = {
            method: evaluate_frame_seats(
                detections,
                scaled_zones,
                method=method,
                seat_width_cm=seat_width_cm,
                min_item_width_cm=min_item_width_cm,
                reservation_classes=reservation_classes,
                cleaning_classes=cleaning_classes,
            )
            for method in VALID_METHODS
        }

        gap_frame_error = 0.0
        for row in group.itertuples(index=False):
            bid = str(row.bench_id)
            gt_free = int(row.free)
            gt_occ = int(row.occupied)
            gt_res = int(row.reserved)
            gt_status = _gt_status_from_counts(gt_free, gt_occ, gt_res)

            for method in VALID_METHODS:
                b_res = results_by_method[method].benches.get(bid)
                if b_res is None:
                    continue
                abs_err = abs(b_res.free - gt_free)
                if method == "gap":
                    gap_frame_error += abs_err
                per_bench_rows.append(
                    {
                        "weights": detector.requested_weights,
                        "image": str(image_name),
                        "bench_id": bid,
                        "method": method,
                        "gt_free": gt_free,
                        "pred_free": b_res.free,
                        "abs_error": abs_err,
                        "exact_match": int(b_res.free == gt_free),
                        "gt_occupied": gt_occ,
                        "pred_occupied": b_res.occupied,
                        "gt_reserved": gt_res,
                        "pred_reserved": b_res.reserved,
                        "gt_status": gt_status,
                        "pred_status": b_res.status,
                        "status_match": int(b_res.status == gt_status),
                    }
                )

        worst_candidates.append(
            (gap_frame_error, str(image_name), img, detections, results_by_method["gap"], scaled_zones)
        )

    errors_df = pd.DataFrame(per_bench_rows)
    if errors_df.empty:
        return pd.DataFrame(), errors_df, pd.DataFrame()

    # Aggregate metrics per method
    avg_ms = float(np.mean(latencies)) if latencies else 0.0
    summary_rows: list[dict[str, Any]] = []
    for method in VALID_METHODS:
        sub = errors_df[errors_df["method"] == method]
        if sub.empty:
            continue
        summary_rows.append(
            {
                "weights": detector.requested_weights,
                "method": method,
                "n_benches": int(len(sub)),
                "mae_free": float(sub["abs_error"].mean()),
                "exact_match_acc": float(sub["exact_match"].mean()),
                "status_accuracy": float(sub["status_match"].mean()) if method == "slot" else float(sub["status_match"].mean()),
                "ms_per_frame": avg_ms,
                "fps": (1000.0 / avg_ms) if avg_ms > 0 else 0.0,
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    # Confusion-style table for slot status
    slot_sub = errors_df[errors_df["method"] == "slot"]
    confusion = pd.crosstab(
        pd.Categorical(slot_sub["gt_status"], categories=list(STATUS_LABELS)),
        pd.Categorical(slot_sub["pred_status"], categories=list(STATUS_LABELS)),
        rownames=["gt_status"],
        colnames=["pred_status"],
        dropna=False,
    )

    # Save top-K worst images by gap seat error with visual overlays
    worst_dir = out_dir / "worst_cases"
    worst_dir.mkdir(parents=True, exist_ok=True)
    worst_candidates.sort(key=lambda item: item[0], reverse=True)
    weight_tag = Path(detector.requested_weights).stem
    for rank, (err_sum, img_name, img, dets, gap_res, zcfg) in enumerate(worst_candidates[:save_worst_k], start=1):
        vis = draw_annotations(img, dets, gap_res, zcfg, fps=(1000.0 / avg_ms) if avg_ms > 0 else None)
        cv2.putText(
            vis,
            f"Worst #{rank} | Total Free-Seat Abs Error (gap): {err_sum:.0f}",
            (12, vis.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (60, 76, 231),
            2,
            cv2.LINE_AA,
        )
        safe_name = f"{rank:02d}_{weight_tag}_err{int(err_sum)}_{Path(img_name).name}"
        cv2.imwrite(str(worst_dir / safe_name), vis)

    return summary_df, errors_df, confusion


def _plot_per_class_ap(per_class_df: pd.DataFrame, out_path: Path) -> None:
    """Save a grouped bar chart of per-class AP@0.5."""
    if per_class_df.empty or per_class_df["ap50"].isna().all():
        return
    pivot = per_class_df.pivot_table(index="class", columns="weights", values="ap50", aggfunc="mean")
    order = [c for c in CANTEEN_CLASSES if c in pivot.index]
    pivot = pivot.reindex(order)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("Per-Class Detection AP@0.5 (Test Set)")
    ax.set_ylabel("AP@0.5")
    ax.set_xlabel("Class")
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_mae_by_method(seat_df: pd.DataFrame, out_path: Path) -> None:
    """Save a bar chart comparing free-seat MAE across slot, capacity, and gap methods."""
    if seat_df.empty:
        return
    pivot = seat_df.pivot_table(index="method", columns="weights", values="mae_free", aggfunc="mean")
    order = [m for m in ("slot", "capacity", "gap") if m in pivot.index]
    pivot = pivot.reindex(order)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("Free-Seat MAE per Bench by Counting Method (Lower is Better)")
    ax.set_ylabel("MAE (seats / bench)")
    ax.set_xlabel("Method")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(confusion: pd.DataFrame, out_path: Path) -> None:
    """Save a confusion-style heatmap for slot bench statuses."""
    if confusion.empty:
        return
    arr = confusion.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(confusion.columns)))
    ax.set_yticks(range(len(confusion.index)))
    ax.set_xticklabels(confusion.columns)
    ax.set_yticklabels(confusion.index)
    ax.set_xlabel("Predicted Status (Slot)")
    ax.set_ylabel("Ground Truth Status")
    ax.set_title("Slot Bench Status Confusion Matrix")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, f"{int(arr[i, j])}", ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_evaluation(
    weights_list: Sequence[str | Path],
    data_yaml: str | Path,
    zones_path: str | Path,
    seat_gt_csv: str | Path,
    out_dir: str | Path,
    images_dir: str | Path | None = None,
    split: str = "test",
    conf: float = 0.35,
    iou: float = 0.5,
    imgsz: int = 960,
    seat_width_cm: float = 50.0,
    min_item_width_cm: float = 25.0,
) -> dict[str, pd.DataFrame]:
    """Run full detection and seat-level evaluation for one or more weight checkpoints."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cfg = load_app_config()
    det_summaries: list[dict[str, Any]] = []
    per_class_all: list[dict[str, Any]] = []
    seat_summaries: list[pd.DataFrame] = []
    bench_errors_all: list[pd.DataFrame] = []
    last_confusion = pd.DataFrame()

    split_img_dir, _ = _resolve_split_dirs(Path(data_yaml), split=split)
    search_dirs: list[Path] = []
    if images_dir is not None:
        search_dirs.append(Path(images_dir))
    if split_img_dir is not None:
        search_dirs.append(split_img_dir)
    search_dirs.extend([Path(seat_gt_csv).parent, Path("data/frames"), Path(".")])

    for w_path in weights_list:
        print(f"\n=== Evaluating weights: {w_path} ===")
        detector = SeatDetector(weights=w_path, conf=conf, iou=iou, imgsz=imgsz)
        if detector.warning_message:
            print(f"[WARN] {detector.warning_message}")

        det_summary, per_class_rows = evaluate_detection(
            detector,
            data_yaml=data_yaml,
            split=split,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
        )
        if det_summary is not None:
            det_summaries.append(det_summary)
            per_class_all.extend(per_class_rows)

        seat_df, errors_df, confusion = evaluate_seat_availability(
            detector=detector,
            zones_path=zones_path,
            seat_gt_csv=seat_gt_csv,
            search_dirs=search_dirs,
            out_dir=out_path,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            seat_width_cm=seat_width_cm,
            min_item_width_cm=min_item_width_cm,
            reservation_classes=cfg["reservation_classes"],
            cleaning_classes=cfg["cleaning_classes"],
        )
        if not seat_df.empty:
            seat_summaries.append(seat_df)
        if not errors_df.empty:
            bench_errors_all.append(errors_df)
        if not confusion.empty:
            last_confusion = confusion

    det_df = pd.DataFrame(det_summaries)
    per_class_df = pd.DataFrame(per_class_all)
    seat_all_df = pd.concat(seat_summaries, ignore_index=True) if seat_summaries else pd.DataFrame()
    errors_all_df = pd.concat(bench_errors_all, ignore_index=True) if bench_errors_all else pd.DataFrame()

    if not det_df.empty:
        det_df.to_csv(out_path / "detection_metrics.csv", index=False)
        print("\nDetection Summary:\n", det_df.to_string(index=False))
    if not per_class_df.empty:
        per_class_df.to_csv(out_path / "per_class_metrics.csv", index=False)
        _plot_per_class_ap(per_class_df, out_path / "per_class_ap.png")
    if not seat_all_df.empty:
        seat_all_df.to_csv(out_path / "seat_metrics.csv", index=False)
        print("\nSeat Availability Summary:\n", seat_all_df.to_string(index=False))
        _plot_mae_by_method(seat_all_df, out_path / "seat_mae_by_method.png")
    if not errors_all_df.empty:
        errors_all_df.to_csv(out_path / "per_bench_errors.csv", index=False)
    if not last_confusion.empty:
        last_confusion.to_csv(out_path / "slot_confusion.csv")
        _plot_confusion_matrix(last_confusion, out_path / "slot_confusion_matrix.png")

    print(f"\nEvaluation outputs written to: {out_path}")
    return {
        "detection": det_df,
        "per_class": per_class_df,
        "seat": seat_all_df,
        "per_bench_errors": errors_all_df,
        "slot_confusion": last_confusion,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    cfg = load_app_config()
    parser = argparse.ArgumentParser(
        description="Evaluate detection (mAP, speed) and seat-availability metrics (gap/slot/capacity)."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(cfg["weights"]),
        help="Model weights path (default from configs/app.yaml).",
    )
    parser.add_argument(
        "--compare-weights",
        nargs="+",
        type=Path,
        default=None,
        help="Optional list of weight files to compare (e.g. for experiments E1/E2).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("configs/data.yaml"),
        help="YOLO dataset YAML path (default: configs/data.yaml).",
    )
    parser.add_argument(
        "--zones",
        type=Path,
        required=True,
        help="Camera zone JSON file matching the evaluation footage.",
    )
    parser.add_argument(
        "--seat-gt",
        type=Path,
        default=Path("data/seat_gt/test_counts.csv"),
        help="CSV with columns: image,bench_id,free,occupied,reserved.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Optional override directory containing images listed in --seat-gt.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results"),
        help="Output directory for CSV reports, plots, and worst-case overlays.",
    )
    parser.add_argument("--split", type=str, default="test", help="Dataset split to evaluate (default: test).")
    parser.add_argument("--conf", type=float, default=float(cfg["conf_threshold"]), help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=float(cfg["iou_threshold"]), help="NMS IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=int(cfg["imgsz"]), help="Inference image size.")
    parser.add_argument(
        "--seat-width",
        type=float,
        default=float(cfg["seat_width_cm"]),
        help="Seat width per person in cm (default from configs/app.yaml).",
    )
    parser.add_argument(
        "--min-item-width",
        type=float,
        default=float(cfg["min_item_width_cm"]),
        help="Minimum width blocked by a reservation item in cm.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for evaluation."""
    parser = build_parser()
    args = parser.parse_args(argv)
    weights_list = args.compare_weights if args.compare_weights else [args.weights]
    run_evaluation(
        weights_list=weights_list,
        data_yaml=args.data,
        zones_path=args.zones,
        seat_gt_csv=args.seat_gt,
        out_dir=args.out,
        images_dir=args.images_dir,
        split=args.split,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        seat_width_cm=args.seat_width,
        min_item_width_cm=args.min_item_width,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
