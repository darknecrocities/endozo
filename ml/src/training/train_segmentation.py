from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

from ml.src.datasets.kvasir_audit import audit_and_split_kvasir, download_kvasir_seg
from ml.src.evaluation.morphology import (
    compute_expected_calibration_error,
    compute_segmentation_metrics,
)
from ml.src.models.segmentation import (
    EndozoSegmentationModel,
    save_checkpoint,
    select_device,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class KvasirSegDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], image_size: int, is_train: bool) -> None:
        self.records = records
        if is_train:
            self.transform = A.Compose(
                [
                    A.Resize(image_size, image_size),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.3),
                    A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-20, 20), p=0.5),
                    A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05, p=0.4),
                    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ]
            )
        else:
            self.transform = A.Compose(
                [
                    A.Resize(image_size, image_size),
                    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ]
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        image_bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mask_gray = cv2.imread(rec["mask_path"], cv2.IMREAD_GRAYSCALE)
        mask_bin = (mask_gray > 127).astype(np.float32)

        augmented = self.transform(image=image_rgb, mask=mask_bin)
        img_tensor = torch.from_numpy(augmented["image"]).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(augmented["mask"]).unsqueeze(0).float()
        return img_tensor, mask_tensor


class BCEDiceLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(2, 3))
        denom = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice_loss = 1.0 - ((2.0 * inter + 1e-6) / (denom + 1e-6)).mean()
        return 0.5 * bce_loss + 0.5 * dice_loss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "untracked"


def evaluate_loader(
    model: EndozoSegmentationModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> tuple[float, dict[str, float]]:
    model.eval()
    losses: list[float] = []
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            losses.append(float(criterion(logits, masks).item()))
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_targets.append(masks.cpu().numpy())

    probs_np = np.concatenate(all_probs, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    metrics = compute_segmentation_metrics(probs_np, targets_np, threshold=threshold)
    metrics["ece"] = compute_expected_calibration_error(probs_np, targets_np)
    return round(float(np.mean(losses)), 4), metrics


def run_training(config_path: Path, data_dir: Path, output_dir: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text())
    seed = int(cfg["training"]["seed"])
    seed_everything(seed)

    device = select_device()
    use_amp = bool(cfg["training"].get("use_amp", True)) and device.type == "cuda"

    dataset_root = download_kvasir_seg(data_dir, cfg["dataset"]["url"])
    audit = audit_and_split_kvasir(
        dataset_root=dataset_root,
        output_dir=output_dir / "audit",
        seed=seed,
        train_ratio=float(cfg["dataset"]["train_ratio"]),
        val_ratio=float(cfg["dataset"]["val_ratio"]),
    )
    splits = json.loads((output_dir / "audit" / "splits.json").read_text())

    img_size = int(cfg["training"]["image_size"])
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["training"].get("num_workers", 2))
    if device.type != "cuda":
        num_workers = 0

    train_loader = DataLoader(
        KvasirSegDataset(splits["train"], img_size, is_train=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        KvasirSegDataset(splits["val"], img_size, is_train=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        KvasirSegDataset(splits["test"], img_size, is_train=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = EndozoSegmentationModel(
        encoder_name=cfg["model"]["encoder_name"],
        encoder_weights=cfg["model"]["encoder_weights"],
        classes=int(cfg["model"]["classes"]),
        dropout_p=float(cfg["model"]["dropout_p"]),
    ).to(device)

    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    epochs = int(cfg["training"]["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict[str, Any]] = []
    best_val_dice = -1.0
    best_epoch = 0
    patience = int(cfg["training"].get("early_stopping_patience", 5))
    no_improve = 0
    ckpt_path = output_dir / "best_kvasir_seg_unet_effb0.pt"
    ckpt_sha = ""
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: list[float] = []
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))

        scheduler.step()
        train_loss = round(float(np.mean(train_losses)), 4)
        val_loss, val_metrics = evaluate_loader(model, val_loader, criterion, device)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice": val_metrics["dice"],
            "val_iou": val_metrics["iou"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "lr": round(float(scheduler.get_last_lr()[0]), 6),
        }
        history.append(row)
        print(f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_dice={val_metrics['dice']:.4f} | val_iou={val_metrics['iou']:.4f}")

        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            best_epoch = epoch
            no_improve = 0
            ckpt_sha = save_checkpoint(
                model,
                ckpt_path,
                metadata={
                    "model_id": "kvasir-seg-unet-effb0-v1",
                    "dataset": "Kvasir-SEG",
                    "architecture": "Unet",
                    "encoder_name": cfg["model"]["encoder_name"],
                    "image_size": img_size,
                    "best_epoch": best_epoch,
                    "val_metrics": val_metrics,
                    "seed": seed,
                },
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}")
                break

    elapsed_s = round(time.perf_counter() - start_time, 2)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    test_loss, test_metrics = evaluate_loader(model, test_loader, criterion, device)

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor() or device.type
    report = {
        "run_name": cfg["experiment_name"],
        "model_id": "kvasir-seg-unet-effb0-v1",
        "dataset": "Kvasir-SEG",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": detect_git_commit(),
        "seed": seed,
        "split_strategy": audit["split_strategy"],
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "device": str(device),
            "accelerator": gpu_name,
            "cuda_available": torch.cuda.is_available(),
            "amp_enabled": use_amp,
            "in_colab": "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ,
        },
        "audit": audit,
        "config": cfg,
        "training_summary": {
            "epochs_completed": len(history),
            "best_epoch": best_epoch,
            "best_val_dice": best_val_dice,
            "elapsed_seconds": elapsed_s,
            "checkpoint_file": ckpt_path.name,
            "checkpoint_sha256": ckpt_sha,
        },
        "test_metrics": {"test_loss": test_loss, **test_metrics},
        "history": history,
        "research_disclaimer": "Research output only — not a diagnosis. Kvasir-SEG masks do not provide clinical histology labels.",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "colab_training_report.json").write_text(json.dumps(report, indent=2))
    (output_dir / "colab_training_report.md").write_text(_format_markdown_report(report))
    return report


def _format_markdown_report(r: dict[str, Any]) -> str:
    tm = r["test_metrics"]
    env = r["environment"]
    ts = r["training_summary"]
    return "\n".join(
        [
            f"# Endozo Google Colab Training Report — `{r['run_name']}`",
            "",
            f"- **Completed (UTC)**: {r['completed_at_utc']}",
            f"- **Dataset**: {r['dataset']} ({r['audit']['valid_unique_pairs']} unique pairs, split `{r['split_strategy']}`)",
            f"- **Hardware**: `{env['accelerator']}` (`device={env['device']}`, PyTorch `{env['pytorch']}`, AMP `{env['amp_enabled']}`)",
            f"- **Checkpoint**: `{ts['checkpoint_file']}` (SHA-256: `{ts['checkpoint_sha256'][:16]}...`)",
            f"- **Best Epoch**: {ts['best_epoch']} / {ts['epochs_completed']} ({ts['elapsed_seconds']}s)",
            "",
            "## Held-Out Test Metrics",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Dice | {tm['dice']:.4f} |",
            f"| IoU | {tm['iou']:.4f} |",
            f"| Precision | {tm['precision']:.4f} |",
            f"| Recall | {tm['recall']:.4f} |",
            f"| Brier Score | {tm['brier_score']:.4f} |",
            f"| Expected Calibration Error (ECE) | {tm['ece']:.4f} |",
            "",
            f"> {r['research_disclaimer']}",
        ]
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train Endozo Kvasir-SEG U-Net baseline")
    parser.add_argument("--config", type=Path, default=Path("ml/configs/kvasir_seg_unet_effb0.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/colab_run"))
    args = parser.parse_args()
    run_training(args.config, args.data_dir, args.output_dir)
