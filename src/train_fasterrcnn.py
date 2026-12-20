"""Fine-tune torchvision Faster R-CNN ResNet50-FPN v2 directly on a YOLO-format dataset."""

from __future__ import annotations

import argparse
import random
import sys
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

    def __init__(self, img_dir: Path, lbl_dir: Path, hflip_prob: float = 0.0) -> None:
        self.img_paths = sorted(
            p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        self.lbl_dir = lbl_dir
        self.hflip_prob = float(hflip_prob)

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        img_path = self.img_paths[index]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f"Could not read training image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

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


def train_fasterrcnn(
    data_yaml: str | Path = "configs/data.yaml",
    epochs: int = 30,
    batch_size: int = 4,
    lr: float = 0.005,
    weight_decay: float = 0.0005,
    patience: int = 10,
    seed: int = 42,
    out_dir: str | Path = "runs/detect/train_fasterrcnn",
    device: str | None = None,
) -> Path:
    """Train Faster R-CNN ResNet50-FPN v2 on the YOLO-format dataset and save ``best.pth``."""
    _seed_everything(seed)
    yaml_path = Path(data_yaml)
    train_imgs, train_lbls, class_names = _resolve_split_dirs(yaml_path, "train")
    val_imgs, val_lbls, _ = _resolve_split_dirs(yaml_path, "val")

    if not train_imgs.exists():
        raise FileNotFoundError(f"Training images directory not found: {train_imgs}")

    train_ds = YoloFormatDetectionDataset(train_imgs, train_lbls, hflip_prob=0.5)
    if len(train_ds) == 0:
        raise RuntimeError(f"No training images found in: {train_imgs}")

    val_ds = YoloFormatDetectionDataset(val_imgs, val_lbls, hflip_prob=0.0) if val_imgs.exists() else None
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=2 if torch.cuda.is_available() else 0, collate_fn=_collate_fn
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
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    save_root = Path(out_dir)
    weights_dir = save_root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_path = weights_dir / "best.pth"

    best_val_loss = float("inf")
    no_improve = 0
    history: list[dict[str, float]] = []

    print(
        f"Training Faster R-CNN ResNet50-FPN v2 on {torch_device} | "
        f"classes={class_names} | train={len(train_ds)} | val={len(val_ds) if val_ds else 0}"
    )

    for epoch in range(1, epochs + 1):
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

        # Compute validation loss (torchvision detection models return losses in train mode under no_grad)
        avg_val_loss = avg_train_loss
        if val_loader is not None:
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

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        print(f"Epoch {epoch:03d}/{epochs:03d} | train_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            no_improve = 0
            torch.save(
                {
                    "architecture": "fasterrcnn_resnet50_fpn_v2",
                    "class_names": class_names,
                    "epoch": epoch,
                    "val_loss": best_val_loss,
                    "model_state_dict": model.state_dict(),
                },
                str(best_path),
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (no val_loss improvement for {patience} epochs).")
                break

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(save_root / "training_log.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss")
    ax.plot(hist_df["epoch"], hist_df["val_loss"], label="Val Loss")
    ax.set_title("Faster R-CNN ResNet50-FPN v2 Training Curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Total Loss")
    ax.legend()
    ax.grid(linestyle="--", alpha=0.4)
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
    parser.add_argument("--batch", type=int, default=4, help="Batch size (default: 4 for T4 GPU).")
    parser.add_argument("--lr", type=float, default=0.005, help="Initial learning rate (default: 0.005).")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (default: 10).")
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
