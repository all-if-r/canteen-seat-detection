"""Fine-tune torchvision Faster R-CNN ResNet50-FPN v2 directly on a YOLO-format dataset."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detector import CANTEEN_CLASSES, _build_fasterrcnn_model

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def _resolve_split_dirs(data_yaml: Path, split: str) -> tuple[Path, Path, list[str]]:
    """Resolve image directory, label directory, and ordered class names from ``configs/data.yaml``."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    base = Path(cfg.get("path", "."))
    if not base.is_absolute():
        cand_cwd = Path.cwd() / base
        cand_yaml = data_yaml.parent / base
        base = cand_cwd if cand_cwd.exists() else cand_yaml

    rel = cfg.get(split)
    if not rel:
        raise ValueError(f"Split '{split}' not defined in {data_yaml}")
    img_dir = Path(rel)
    if not img_dir.is_absolute():
        img_dir = base / img_dir

    parts = list(img_dir.parts)
    lbl_dir = img_dir.parent / "labels"
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            lbl_parts = list(parts)
            lbl_parts[idx] = "labels"
            lbl_dir = Path(*lbl_parts)
            break

    names_raw = cfg.get("names", {})
    if isinstance(names_raw, dict):
        class_names = [str(names_raw[k]) for k in sorted(names_raw.keys(), key=int)]
    elif isinstance(names_raw, list):
        class_names = [str(v) for v in names_raw]
    else:
        class_names = list(CANTEEN_CLASSES)

    return img_dir, lbl_dir, class_names


class YoloFormatDetectionDataset(Dataset):
    """PyTorch Dataset that reads images and YOLO-format ``.txt`` labels for torchvision detectors."""

    def __init__(
        self,
        img_dir: Path,
        lbl_dir: Path,
        hflip_prob: float = 0.0,
        color_jitter: bool = False,
        max_side: int = 1280,
    ) -> None:
        self.img_paths = sorted(
            p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        self.lbl_dir = lbl_dir
        self.hflip_prob = float(hflip_prob)
        self.color_jitter = bool(color_jitter)
        self.max_side = int(max_side)

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        img_path = self.img_paths[index]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f"Could not read training image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        # Downscale huge 4K frames to keep memory & training speed consistent
        if self.max_side > 0 and max(h, w) > self.max_side:
            scale = self.max_side / float(max(h, w))
            w = int(round(w * scale))
            h = int(round(h * scale))
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)

        boxes: list[list[float]] = []
        labels: list[int] = []
        lbl_path = self.lbl_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                xc, yc, bw, bh = (float(v) for v in parts[1:5])
                x1 = max(0.0, (xc - bw / 2.0) * w)
                y1 = max(0.0, (yc - bh / 2.0) * h)
                x2 = min(float(w), (xc + bw / 2.0) * w)
                y2 = min(float(h), (yc + bh / 2.0) * h)
                if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                    boxes.append([x1, y1, x2, y2])
                    # torchvision Faster R-CNN reserves label 0 for background
                    labels.append(cls_id + 1)

        if self.hflip_prob > 0.0 and random.random() < self.hflip_prob:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            boxes = [[float(w) - b[2], b[1], float(w) - b[0], b[3]] for b in boxes]

        if self.color_jitter and random.random() < 0.5:
            alpha = random.uniform(0.85, 1.15)  # contrast
            beta = random.uniform(-18.0, 18.0)  # brightness
            rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        image_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([index]),
        }
        return image_tensor, target


def _collate_fn(batch: list[Any]) -> tuple[list[Any], list[Any]]:
    return tuple(zip(*batch))  # type: ignore[return-value]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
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
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0.0, 1.0, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


@torch.no_grad()
def evaluate_val_map(
    model: torch.nn.Module,
    val_loader: DataLoader,
    class_names: list[str],
    device: torch.device,
    conf_for_pr: float = 0.35,
) -> dict[str, Any]:
    """Compute COCO-style mAP@0.5, mAP@0.5:0.95, precision, recall, and per-class AP on ``val_loader``."""
    model.eval()
    num_cls = len(class_names)
    gt_by_cls: dict[int, dict[int, np.ndarray]] = {c: {} for c in range(1, num_cls + 1)}
    preds_by_cls: dict[int, list[tuple[int, float, np.ndarray]]] = {c: [] for c in range(1, num_cls + 1)}
    latencies_ms: list[float] = []

    for images, targets in val_loader:
        imgs_dev = [img.to(device) for img in images]
        t0 = time.perf_counter()
        outputs = model(imgs_dev)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms / max(1, len(images)))

        for out, tgt in zip(outputs, targets):
            img_id = int(tgt["image_id"].item())
            gt_boxes = tgt["boxes"].cpu().numpy()
            gt_labels = tgt["labels"].cpu().numpy().astype(int)
            for c in range(1, num_cls + 1):
                mask = gt_labels == c
                if np.any(mask):
                    gt_by_cls[c][img_id] = gt_boxes[mask]

            p_boxes = out["boxes"].detach().cpu().numpy()
            p_scores = out["scores"].detach().cpu().numpy()
            p_labels = out["labels"].detach().cpu().numpy().astype(int)
            for box, score, cls_id in zip(p_boxes, p_scores, p_labels):
                if float(score) < 0.05 or cls_id not in preds_by_cls:
                    continue
                preds_by_cls[cls_id].append((img_id, float(score), box))

    iou_thresholds = np.linspace(0.5, 0.95, 10)
    per_class: list[dict[str, Any]] = []

    for c_idx, cls_name in enumerate(class_names, start=1):
        gt_map = gt_by_cls[c_idx]
        n_gt = sum(len(b) for b in gt_map.values())
        preds = sorted(preds_by_cls[c_idx], key=lambda item: item[1], reverse=True)
        if n_gt == 0:
            per_class.append(
                {"class": cls_name, "instances": 0, "precision": 0.0, "recall": 0.0, "ap50": 0.0, "ap50_95": 0.0}
            )
            continue

        aps: list[float] = []
        prec50 = 0.0
        rec50 = 0.0
        for thr in iou_thresholds:
            matched = {k: np.zeros(len(v), dtype=bool) for k, v in gt_map.items()}
            tp = np.zeros(len(preds), dtype=np.float32)
            fp = np.zeros(len(preds), dtype=np.float32)
            for idx, (img_id, _score, box) in enumerate(preds):
                g = gt_map.get(img_id)
                if g is None or len(g) == 0:
                    fp[idx] = 1.0
                    continue
                ious = _box_iou_matrix(box[None, :], g)[0]
                best_j = int(np.argmax(ious))
                if ious[best_j] >= thr and not matched[img_id][best_j]:
                    matched[img_id][best_j] = True
                    tp[idx] = 1.0
                else:
                    fp[idx] = 1.0
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            rec = tp_cum / max(1, n_gt)
            prec = tp_cum / np.maximum(1e-9, tp_cum + fp_cum)
            aps.append(_compute_ap(rec, prec))
            if abs(thr - 0.5) < 1e-6:
                conf_mask = [p[1] >= conf_for_pr for p in preds]
                tp_conf = float(np.sum(tp[conf_mask])) if preds else 0.0
                n_pred = int(sum(conf_mask))
                prec50 = tp_conf / n_pred if n_pred > 0 else 0.0
                rec50 = tp_conf / n_gt

        per_class.append(
            {
                "class": cls_name,
                "instances": int(n_gt),
                "precision": float(prec50),
                "recall": float(rec50),
                "ap50": float(aps[0]),
                "ap50_95": float(np.mean(aps)),
            }
        )

    valid = [r for r in per_class if r["instances"] > 0]
    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    return {
        "mAP50": float(np.mean([r["ap50"] for r in valid])) if valid else 0.0,
        "mAP50_95": float(np.mean([r["ap50_95"] for r in valid])) if valid else 0.0,
        "precision": float(np.mean([r["precision"] for r in valid])) if valid else 0.0,
        "recall": float(np.mean([r["recall"] for r in valid])) if valid else 0.0,
        "ms_per_image": avg_ms,
        "per_class": per_class,
    }


def train_fasterrcnn(
    data_yaml: str | Path = "configs/data.yaml",
    epochs: int = 30,
    batch_size: int = 4,
    lr: float = 0.0001,
    weight_decay: float = 0.0001,
    patience: int = 10,
    seed: int = 42,
    out_dir: str | Path = "runs/detect/train_fasterrcnn",
    device: str | None = None,
) -> Path:
    """Train Faster R-CNN ResNet50-FPN v2 with AdamW, warmup, per-epoch mAP validation, and early stopping."""
    _seed_everything(seed)
    yaml_path = Path(data_yaml)
    train_imgs, train_lbls, class_names = _resolve_split_dirs(yaml_path, "train")
    val_imgs, val_lbls, _ = _resolve_split_dirs(yaml_path, "val")

    if not train_imgs.exists():
        raise FileNotFoundError(f"Training images directory not found: {train_imgs}")

    train_ds = YoloFormatDetectionDataset(train_imgs, train_lbls, hflip_prob=0.5, color_jitter=True)
    if len(train_ds) == 0:
        raise RuntimeError(f"No training images found in: {train_imgs}")

    val_ds = YoloFormatDetectionDataset(val_imgs, val_lbls, hflip_prob=0.0, color_jitter=False) if val_imgs.exists() else None
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2 if torch.cuda.is_available() else 0,
        collate_fn=_collate_fn,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=_collate_fn)
        if val_ds is not None and len(val_ds) > 0
        else None
    )

    torch_device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = _build_fasterrcnn_model(num_classes=len(class_names) + 1, pretrained_backbone=True)
    model.to(torch_device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    warmup_epochs = min(2, max(1, epochs // 10))

    def _lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs + 1)
        progress = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    save_root = Path(out_dir)
    weights_dir = save_root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_path = weights_dir / "best.pth"

    best_score = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, Any] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    print(
        f"Training Faster R-CNN ResNet50-FPN v2 on {torch_device} | "
        f"optimizer=AdamW(lr={lr}, wd={weight_decay}) | "
        f"classes={class_names} | train={len(train_ds)} | val={len(val_ds) if val_ds else 0}"
    )

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for images, targets in train_loader:
            images = [img.to(torch_device) for img in images]
            targets = [{k: v.to(torch_device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            optimizer.step()

            train_loss_sum += float(loss.item())
            train_batches += 1

        scheduler.step()
        avg_train_loss = train_loss_sum / max(1, train_batches)

        # Evaluate validation loss and validation mAP@0.5 / mAP@0.5:0.95
        avg_val_loss = avg_train_loss
        val_m = {"mAP50": 0.0, "mAP50_95": 0.0, "precision": 0.0, "recall": 0.0, "ms_per_image": 0.0, "per_class": []}
        if val_loader is not None:
            model.train()
            val_loss_sum = 0.0
            val_batches = 0
            with torch.no_grad():
                for images, targets in val_loader:
                    images = [img.to(torch_device) for img in images]
                    targets = [{k: v.to(torch_device) for k, v in t.items()} for t in targets]
                    loss_dict = model(images, targets)
                    val_loss_sum += float(sum(loss_dict.values()).item())
                    val_batches += 1
            avg_val_loss = val_loss_sum / max(1, val_batches)
            val_m = evaluate_val_map(model, val_loader, class_names, torch_device)

        dt_ep = time.perf_counter() - t_ep
        fitness = 0.1 * val_m["mAP50"] + 0.9 * val_m["mAP50_95"] if val_loader is not None else -avg_train_loss

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "precision": val_m["precision"],
                "recall": val_m["recall"],
                "mAP50": val_m["mAP50"],
                "mAP50_95": val_m["mAP50_95"],
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        print(
            f"Epoch {epoch:03d}/{epochs:03d} ({dt_ep:4.1f}s) | "
            f"train_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f} | "
            f"P={val_m['precision']:.3f} R={val_m['recall']:.3f} "
            f"mAP50={val_m['mAP50']:.3f} mAP50-95={val_m['mAP50_95']:.3f}"
        )

        if fitness > best_score:
            best_score = fitness
            best_epoch = epoch
            best_val_metrics = val_m
            no_improve = 0
            torch.save(
                {
                    "architecture": "fasterrcnn_resnet50_fpn_v2",
                    "class_names": class_names,
                    "epoch": epoch,
                    "val_loss": avg_val_loss,
                    "val_mAP50": val_m["mAP50"],
                    "val_mAP50_95": val_m["mAP50_95"],
                    "model_state_dict": model.state_dict(),
                },
                str(best_path),
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(
                    f"Early stopping at epoch {epoch} "
                    f"(no mAP improvement for {patience} epochs; best epoch={best_epoch})."
                )
                break

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(save_root / "results.csv", index=False)

    # Print final validation breakdown for best epoch
    if best_val_metrics is not None and best_val_metrics.get("per_class"):
        print(f"\nBest Faster R-CNN Validation Results (Epoch {best_epoch}):")
        print(
            f"  {'all':12s} | P={best_val_metrics['precision']:.3f} R={best_val_metrics['recall']:.3f} "
            f"mAP50={best_val_metrics['mAP50']:.3f} mAP50-95={best_val_metrics['mAP50_95']:.3f} | "
            f"speed={best_val_metrics['ms_per_image']:.1f}ms/img"
        )
        for row in best_val_metrics["per_class"]:
            print(
                f"  {row['class']:12s} | instances={row['instances']:4d} | "
                f"P={row['precision']:.3f} R={row['recall']:.3f} "
                f"mAP50={row['ap50']:.3f} mAP50-95={row['ap50_95']:.3f}"
            )
        pd.DataFrame(best_val_metrics["per_class"]).to_csv(save_root / "per_class_val.csv", index=False)

    # Plot 2-panel training curves (Loss + Validation mAP)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss")
    axes[0].plot(hist_df["epoch"], hist_df["val_loss"], label="Val Loss")
    axes[0].set_title("Faster R-CNN Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.4)

    axes[1].plot(hist_df["epoch"], hist_df["mAP50"], label="Val mAP@0.5")
    axes[1].plot(hist_df["epoch"], hist_df["mAP50_95"], label="Val mAP@0.5:0.95")
    axes[1].plot(hist_df["epoch"], hist_df["precision"], "--", alpha=0.7, label="Precision")
    axes[1].plot(hist_df["epoch"], hist_df["recall"], "--", alpha=0.7, label="Recall")
    axes[1].set_title(f"Faster R-CNN Validation Metrics (Best Ep {best_epoch})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(save_root / "results.png", dpi=150)
    plt.close(fig)

    print(f"Best Faster R-CNN checkpoint saved to: {best_path}")
    return best_path


def build_parser() -> argparse.ArgumentParser:
    """Build command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Train Faster R-CNN ResNet50-FPN v2 on the project's YOLO-format dataset."
    )
    parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"), help="Dataset YAML path.")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs (default: 30).")
    parser.add_argument("--batch", type=int, default=4, help="Batch size (default: 4 for GPU).")
    parser.add_argument("--lr", type=float, default=0.0001, help="Peak AdamW learning rate (default: 1e-4).")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience on mAP (default: 10).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/detect/train_fasterrcnn"),
        help="Output run directory.",
    )
    parser.add_argument("--device", type=str, default=None, help="Device override ('cuda' or 'cpu').")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Faster R-CNN training."""
    parser = build_parser()
    args = parser.parse_args(argv)
    train_fasterrcnn(
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        out_dir=args.out,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
