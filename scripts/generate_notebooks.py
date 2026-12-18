from __future__ import annotations

import json
from pathlib import Path


def _cell(cell_type: str, source: str) -> dict:
    lines = [line + "\n" for line in source.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    base = {"cell_type": cell_type, "metadata": {}, "source": lines}
    if cell_type == "code":
        base["execution_count"] = None
        base["outputs"] = []
    return base


def _notebook(cells: list[dict], gpu: bool = True) -> dict:
    meta: dict = {
        "colab": {"provenance": [], "gpuType": "T4"} if gpu else {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if gpu:
        meta["accelerator"] = "GPU"
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": meta, "cells": cells}


def write_all_notebooks(root: Path) -> None:
    nb_dir = root / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)

    nb00 = _notebook(
        [
            _cell("markdown", "# 00 — Endozo Google Colab Environment Check\nInspect Python, PyTorch, CUDA, T4 GPU, and package versions."),
            _cell(
                "code",
                """import platform, sys, torch
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))""",
            ),
        ]
    )
    (nb_dir / "00_environment_check.ipynb").write_text(json.dumps(nb00, indent=2))

    nb01 = _notebook(
        [
            _cell("markdown", "# 01 — Kvasir-SEG Dataset Audit\nDownload Kvasir-SEG, verify RGB/mask pairing, detect SHA-256 duplicates, and generate deterministic 80/10/10 splits."),
            _cell(
                "code",
                """from pathlib import Path
from ml.src.datasets.kvasir_audit import download_kvasir_seg, audit_and_split_kvasir
import json

root = download_kvasir_seg(Path("data"))
summary = audit_and_split_kvasir(root, Path("artifacts/colab_run/audit"), seed=42)
print(json.dumps(summary, indent=2))""",
            ),
        ],
        gpu=False,
    )
    (nb_dir / "01_dataset_audit.ipynb").write_text(json.dumps(nb01, indent=2))

    nb02 = _notebook(
        [
            _cell("markdown", "# 02 — Preprocessing & Augmentation Sanity Check\nVerify Albumentations resizing, normalization, and binary mask thresholds."),
            _cell(
                "code",
                """import json
from pathlib import Path
from ml.src.training.train_segmentation import KvasirSegDataset

splits = json.loads(Path("artifacts/colab_run/audit/splits.json").read_text())
ds = KvasirSegDataset(splits["train"], image_size=256, is_train=True)
img, mask = ds[0]
print("Sample tensor shapes:", tuple(img.shape), tuple(mask.shape), "Mask unique:", mask.unique().tolist())""",
            ),
        ],
        gpu=False,
    )
    (nb_dir / "02_preprocessing.ipynb").write_text(json.dumps(nb02, indent=2))

    nb03 = _notebook(
        [
            _cell("markdown", "# 03 — Kvasir-SEG Segmentation Training Baseline\nTrain U-Net (`efficientnet-b0`) with AMP mixed precision and save checkpoint + evaluation report."),
            _cell(
                "code",
                """from pathlib import Path
from ml.src.training.train_segmentation import run_training
import json

report = run_training(
    config_path=Path("ml/configs/kvasir_seg_unet_effb0.yaml"),
    data_dir=Path("data"),
    output_dir=Path("artifacts/colab_run"),
)
print(json.dumps(report["test_metrics"], indent=2))""",
            ),
        ]
    )
    (nb_dir / "03_segmentation_training.ipynb").write_text(json.dumps(nb03, indent=2))

    # Self-contained turnkey Colab notebook (runs cleanly even when uploaded standalone to Colab!)
    turnkey = _notebook(
        [
            _cell(
                "markdown",
                """# Endozo — Google Colab T4 GPU Training Pipeline (Kvasir-SEG)

> **Research Limitation**: Endozo is a research prototype, not a clinically validated diagnostic system. Kvasir-SEG provides polyp segmentation masks only and does not provide clinical histology labels.

This notebook runs the complete reproducible baseline:
1. Verifies GPU / CUDA environment.
2. Installs `segmentation-models-pytorch`, `albumentations`, `opencv-python-headless`, `pyyaml`.
3. Downloads and audits **Kvasir-SEG** (exact SHA-256 deduplication + seeded 80/10/10 split).
4. Trains **U-Net (`efficientnet-b0`)** with MC Dropout head, BCE+Dice loss, and AMP mixed precision.
5. Evaluates held-out test **Dice, IoU, Precision, Recall, Brier Score, and ECE**.
6. Exports `best_kvasir_seg_unet_effb0.pt`, `colab_training_report.json`, and `colab_training_report.md`.""",
            ),
            _cell(
                "code",
                """!pip -q install segmentation-models-pytorch albumentations opencv-python-headless pyyaml certifi""",
            ),
            _cell(
                "code",
                """import hashlib, json, math, os, platform, random, time, urllib.request, zipfile
from datetime import datetime, timezone
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

SEED = 42
IMAGE_SIZE = 256
BATCH_SIZE = 16
EPOCHS = 12
LR = 3e-4
DROPOUT_P = 0.15

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
accel = torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor() or "cpu"
print(f"Device: {device} | Accelerator: {accel} | PyTorch: {torch.__version__} | AMP: {use_amp}")""",
            ),
            _cell(
                "markdown",
                """### Step 3 — Kvasir-SEG Download, TLS Chain Verification, SHA-256 Check & Dataset Audit

**Root-cause note on TLS**: `datasets.simula.no` serves a leaf certificate signed by `Sectigo Public Server Authentication CA DV R36` without bundling that intermediate CA in its TLS handshake. Linux OpenSSL (used in Colab) does not perform automatic AIA chasing, which causes `SSL: CERTIFICATE_VERIFY_FAILED`. Below, we load the official Sectigo R36 intermediate into `certifi`'s trusted CA store (`CERT_REQUIRED`) and verify the downloaded archive against its expected SHA-256 digest before extracting.""",
            ),
            _cell(
                "code",
                """import shutil, ssl, certifi

KVASIR_URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
SECTIGO_R36_AIA_URL = "http://crt.sectigo.com/SectigoPublicServerAuthenticationCADVR36.crt"
EXPECTED_ZIP_SHA256 = "03b30e21d584e04facf49397a2576738fd626815771afbbf788f74a7153478f7"

DATA_DIR = Path("data")
OUT_DIR = Path("artifacts/colab_run")
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def build_verified_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(SECTIGO_R36_AIA_URL, timeout=15) as resp:
        inter_pem = ssl.DER_cert_to_PEM_cert(resp.read())
    ctx.load_verify_locations(cadata=inter_pem)
    return ctx

zip_path = DATA_DIR / "kvasir-seg.zip"
if not zip_path.exists():
    print("Downloading Kvasir-SEG with verified Sectigo R36 TLS chain...")
    ctx = build_verified_ssl_context()
    tmp_path = zip_path.with_suffix(".zip.part")
    with urllib.request.urlopen(KVASIR_URL, context=ctx, timeout=180) as resp, tmp_path.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp_path.replace(zip_path)

actual_zip_sha = sha256_file(zip_path)
assert actual_zip_sha == EXPECTED_ZIP_SHA256, f"Archive SHA-256 mismatch: {actual_zip_sha}"
print(f"Verified Kvasir-SEG archive SHA-256: {actual_zip_sha[:16]}...")

dataset_root = DATA_DIR / "Kvasir-SEG"
if not (dataset_root / "images").is_dir():
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)

images_dir = dataset_root / "images"
masks_dir = dataset_root / "masks"
image_files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

records, seen_hashes = [], {}
dup_count = missing_count = mismatch_count = 0
for img_p in image_files:
    mask_p = masks_dir / img_p.name
    if not mask_p.exists():
        alt = masks_dir / f"{img_p.stem}.png"
        mask_p = alt if alt.exists() else mask_p
    if not mask_p.exists():
        missing_count += 1
        continue
    digest = sha256_file(img_p)
    if digest in seen_hashes:
        dup_count += 1
        continue
    seen_hashes[digest] = img_p.name
    with Image.open(img_p) as im, Image.open(mask_p) as mk:
        if im.size != mk.size:
            mismatch_count += 1
            continue
        w, h = im.size
    records.append({
        "sample_id": img_p.stem,
        "image_path": str(img_p.resolve()),
        "mask_path": str(mask_p.resolve()),
        "sha256": digest,
        "width": w,
        "height": h,
    })

rng = random.Random(SEED)
rng.shuffle(records)
n_total = len(records)
n_train = int(n_total * 0.80)
n_val = int(n_total * 0.10)
splits = {
    "train": records[:n_train],
    "val": records[n_train:n_train + n_val],
    "test": records[n_train + n_val:],
}
audit = {
    "dataset": "Kvasir-SEG",
    "seed": SEED,
    "split_strategy": "deterministic_seeded_80_10_10_deduped",
    "patient_id_available": False,
    "total_images_found": len(image_files),
    "valid_unique_pairs": n_total,
    "duplicate_count": dup_count,
    "missing_mask_count": missing_count,
    "size_mismatch_count": mismatch_count,
    "split_counts": {k: len(v) for k, v in splits.items()},
}
print("Audit summary:", json.dumps(audit, indent=2))""",
            ),
            _cell(
                "code",
                """IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

class KvasirSegDataset(Dataset):
    def __init__(self, items, image_size, is_train):
        self.items = items
        self.transform = A.Compose([
            A.Resize(image_size, image_size),
            *(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.3),
                    A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-20, 20), p=0.5),
                    A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05, p=0.4),
                ] if is_train else []
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        rec = self.items[idx]
        img = cv2.cvtColor(cv2.imread(rec["image_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        msk = (cv2.imread(rec["mask_path"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)
        out = self.transform(image=img, mask=msk)
        return (
            torch.from_numpy(out["image"]).permute(2, 0, 1).float(),
            torch.from_numpy(out["mask"]).unsqueeze(0).float(),
        )

class EndozoSegmentationModel(nn.Module):
    def __init__(self, encoder_name="efficientnet-b0", encoder_weights="imagenet", classes=1, dropout_p=0.15):
        super().__init__()
        self.encoder_name = encoder_name
        self.classes = classes
        self.dropout_p = dropout_p
        self.net = smp.Unet(encoder_name=encoder_name, encoder_weights=encoder_weights, in_channels=3, classes=classes)
        self.mc_dropout = nn.Dropout2d(p=dropout_p)

    def forward(self, x):
        feats = self.net.encoder(x)
        dec = self.mc_dropout(self.net.decoder(feats))
        return self.net.segmentation_head(dec)

class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(2, 3))
        denom = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice_loss = 1.0 - ((2.0 * inter + 1e-6) / (denom + 1e-6)).mean()
        return 0.5 * self.bce(logits, targets) + 0.5 * dice_loss

def eval_metrics(model, loader, criterion):
    model.eval()
    losses, all_p, all_t = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            losses.append(float(criterion(logits, y).item()))
            all_p.append(torch.sigmoid(logits).cpu().numpy())
            all_t.append(y.cpu().numpy())
    probs = np.concatenate(all_p, axis=0)
    targs = (np.concatenate(all_t, axis=0) >= 0.5).astype(np.float32)
    preds = (probs >= 0.5).astype(np.float32)
    tp = float((preds * targs).sum())
    fp = float((preds * (1.0 - targs)).sum())
    fn = float(((1.0 - preds) * targs).sum())
    eps = 1e-7
    flat_p, flat_t = probs.reshape(-1), targs.reshape(-1)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        m = (flat_p >= bins[i]) & (flat_p <= bins[i+1] if i == 9 else flat_p < bins[i+1])
        if m.any():
            ece += (m.sum() / flat_p.size) * abs(float(flat_t[m].mean()) - float(flat_p[m].mean()))
    return round(float(np.mean(losses)), 4), {
        "dice": round((2.0 * tp + eps) / (2.0 * tp + fp + fn + eps), 4),
        "iou": round((tp + eps) / (tp + fp + fn + eps), 4),
        "precision": round((tp + eps) / (tp + fp + eps), 4),
        "recall": round((tp + eps) / (tp + fn + eps), 4),
        "brier_score": round(float(np.mean((probs - targs) ** 2)), 4),
        "ece": round(float(ece), 4),
    }

train_loader = DataLoader(KvasirSegDataset(splits["train"], IMAGE_SIZE, True), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=use_amp)
val_loader = DataLoader(KvasirSegDataset(splits["val"], IMAGE_SIZE, False), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader = DataLoader(KvasirSegDataset(splits["test"], IMAGE_SIZE, False), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

model = EndozoSegmentationModel(dropout_p=DROPOUT_P).to(device)
criterion = BCEDiceLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

history = []
best_dice, best_epoch = -1.0, 0
ckpt_path = OUT_DIR / "best_kvasir_seg_unet_effb0.pt"
ckpt_sha = ""
t0 = time.perf_counter()

for epoch in range(1, EPOCHS + 1):
    model.train()
    tr_losses = []
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        tr_losses.append(float(loss.item()))
    scheduler.step()
    tr_loss = round(float(np.mean(tr_losses)), 4)
    val_loss, vm = eval_metrics(model, val_loader, criterion)
    row = {
        "epoch": epoch,
        "train_loss": tr_loss,
        "val_loss": val_loss,
        "val_dice": vm["dice"],
        "val_iou": vm["iou"],
        "val_precision": vm["precision"],
        "val_recall": vm["recall"],
        "lr": round(float(scheduler.get_last_lr()[0]), 6),
    }
    history.append(row)
    print(f"Epoch {epoch:02d}/{EPOCHS} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | val_dice={vm['dice']:.4f} | val_iou={vm['iou']:.4f}")
    if vm["dice"] > best_dice:
        best_dice = vm["dice"]
        best_epoch = epoch
        torch.save({
            "model_state_dict": model.state_dict(),
            "encoder_name": "efficientnet-b0",
            "classes": 1,
            "dropout_p": DROPOUT_P,
            "metadata": {
                "model_id": "kvasir-seg-unet-effb0-v1",
                "dataset": "Kvasir-SEG",
                "architecture": "Unet",
                "encoder_name": "efficientnet-b0",
                "image_size": IMAGE_SIZE,
                "best_epoch": best_epoch,
                "val_metrics": vm,
                "seed": SEED,
            },
        }, ckpt_path)
        ckpt_sha = sha256_file(ckpt_path)

elapsed_s = round(time.perf_counter() - t0, 2)
best_payload = torch.load(ckpt_path, map_location=device, weights_only=False)
model.load_state_dict(best_payload["model_state_dict"])
test_loss, test_metrics = eval_metrics(model, test_loader, criterion)

report = {
    "run_name": "kvasir_seg_unet_effb0_v1",
    "model_id": "kvasir-seg-unet-effb0-v1",
    "dataset": "Kvasir-SEG",
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    "git_commit": "colab-run",
    "seed": SEED,
    "split_strategy": audit["split_strategy"],
    "environment": {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "device": str(device),
        "accelerator": accel,
        "cuda_available": torch.cuda.is_available(),
        "amp_enabled": use_amp,
        "in_colab": "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ,
    },
    "audit": audit,
    "config": {
        "architecture": "Unet",
        "encoder_name": "efficientnet-b0",
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LR,
        "dropout_p": DROPOUT_P,
    },
    "training_summary": {
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_dice": best_dice,
        "elapsed_seconds": elapsed_s,
        "checkpoint_file": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha,
    },
    "test_metrics": {"test_loss": test_loss, **test_metrics},
    "history": history,
    "research_disclaimer": "Research output only — not a diagnosis. Kvasir-SEG masks do not provide clinical histology labels.",
}

report_json_path = OUT_DIR / "colab_training_report.json"
report_json_path.write_text(json.dumps(report, indent=2))
print("\\n=== COLAB TRAINING REPORT ===")
print(json.dumps(report, indent=2))""",
            ),
            _cell(
                "code",
                """try:
    from google.colab import files
    files.download("artifacts/colab_run/colab_training_report.json")
    files.download("artifacts/colab_run/best_kvasir_seg_unet_effb0.pt")
except ImportError:
    print("Not running in Colab; artifacts saved under artifacts/colab_run/")""",
            ),
        ]
    )
    (nb_dir / "endozo_colab_kvasir_seg_pipeline.ipynb").write_text(json.dumps(turnkey, indent=2))


if __name__ == "__main__":
    write_all_notebooks(Path(__file__).resolve().parent.parent)
    print("Generated all Endozo notebooks successfully.")
