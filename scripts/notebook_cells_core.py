from __future__ import annotations


def cell(cell_type: str, source: str) -> dict:
    lines = [line + "\n" for line in source.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    base: dict = {"cell_type": cell_type, "metadata": {}, "source": lines}
    if cell_type == "code":
        base["execution_count"] = None
        base["outputs"] = []
    return base


def build_core_cells() -> list[dict]:
    return [
        cell(
            "markdown",
            """# Endozo v2 — Boundary-Aware Transformer Polyp Segmentation & Calibrated Uncertainty on Kvasir-SEG

**Type**: Executable Research Paper & Reproducible Google Colab Pipeline  
**Model**: `FPN + MiT-B2` (Mix Vision Transformer, `26.1M` params) at `352 × 352`  
**Loss**: PraNet / F3Net Boundary-Aware Structure Loss ($\\mathcal{L}_{w\\text{-BCE}} + \\mathcal{L}_{w\\text{-IoU}}$)  
**Calibration & Uncertainty**: 5-Pass MC Dropout + 4-View TTA + Post-Hoc Temperature Scaling ($T^*$)  
**Repository**: `https://github.com/darknecrocities/endozo`

> **Important Research Limitation**: Endozo is a software-only medical AI research prototype, not a medical device or clinically validated diagnostic system. Kvasir-SEG provides polyp segmentation masks only and does not include clinical histology labels or patient-level identifiers. Outputs must never be used for clinical diagnosis or treatment decisions.

---

## Abstract & Research Question

Colorectal polyp segmentation in white-light colonoscopy suffers from low mucosal contrast, flat lesion morphology, specular glare, and ambiguous polyp-mucosa boundaries. In our v1 baseline (`U-Net + EfficientNet-B0`, `256×256`, unweighted BCE+Dice), held-out test performance reached **Dice `0.8997`**, **IoU `0.8177`**, and **ECE `0.0124`**.

**Research Question**: Does replacing the local CNN encoder and unweighted loss with a hierarchical Mix Vision Transformer (`MiT-B2` + `FPN`) at `352×352`, trained under PraNet boundary-aware structure loss with endoscopy-specific augmentations, EMA weights, 4-view TTA, and post-hoc temperature scaling, measurably improve boundary overlap (Dice/IoU) and probability calibration (ECE/Brier) on the exact same Kvasir-SEG split?""",
        ),
        cell(
            "markdown",
            """---
## Section 1 — Environment & Dependencies

- **Objective**: Install pinned computer-vision, augmentation, and TLS-verification packages in the Colab runtime.
- **Libraries**: `segmentation-models-pytorch` (FPN + MiT-B2), `albumentations` (endoscopy augmentations), `opencv-python-headless` (pixel morphology & CLAHE), `matplotlib` (paper figures), `certifi` (strict TLS CA store).
- **Verification**: Cell exits cleanly with code 0.""",
        ),
        cell(
            "code",
            """!pip -q install segmentation-models-pytorch albumentations opencv-python-headless matplotlib pyyaml certifi""",
        ),
        cell(
            "markdown",
            """---
## Section 2 — Hardware Detection & Reproducibility Protocol

- **Objective**: Inspect GPU hardware (Tesla T4 + VRAM), lock all RNG seeds (`SEED = 42`), and declare the complete v2 hyperparameter manifest.
- **ML Rationale**: Differential learning rates (`1e-4` encoder vs `5e-4` decoder) prevent corrupting ImageNet-pretrained Mix Transformer attention weights while letting the FPN decoder adapt rapidly.
- **Verification**: Prints `Device: cuda | Accelerator: Tesla T4 | AMP: True`.""",
        ),
        cell(
            "code",
            """import copy, hashlib, json, math, os, platform, random, shutil, ssl, time, urllib.request, zipfile
from datetime import datetime, timezone
from pathlib import Path

import albumentations as A
import certifi
import cv2
import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

CFG = {
    "run_name": "kvasir_seg_fpn_mitb2_v2",
    "model_id": "kvasir-seg-fpn-mitb2-v2",
    "architecture": "FPN",
    "encoder_name": "mit_b2",
    "image_size": 352,
    "batch_size": 12,
    "epochs": 25,
    "warmup_epochs": 2,
    "encoder_lr": 1e-4,
    "decoder_lr": 5e-4,
    "weight_decay": 1e-4,
    "dropout_p": 0.15,
    "ema_decay": 0.992,
    "grad_clip": 1.0,
    "early_stopping_patience": 7,
    "seed": 42,
    "mc_dropout_passes": 5,
    "tta_views": 4,
}

V1_BASELINE = {
    "run_name": "kvasir_seg_unet_effb0_v1",
    "dice": 0.8997,
    "iou": 0.8177,
    "precision": 0.9031,
    "recall": 0.8963,
    "brier_score": 0.0237,
    "ece": 0.0124,
}

random.seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CFG["seed"])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
accel = torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor() or "cpu"
vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if device.type == "cuda" else 0.0
print(f"Device: {device} | Accelerator: {accel} ({vram_gb} GB VRAM) | PyTorch: {torch.__version__} | AMP: {use_amp}")
print("Hyperparameter Manifest:", json.dumps(CFG, indent=2))""",
        ),
        cell(
            "markdown",
            """---
## Section 3 — Dataset Acquisition, Verified TLS Chain, SHA-256 Check & Audit

- **Objective**: Download **Kvasir-SEG** (`1,000` polyp images + binary masks), verify cryptographic archive integrity, audit image-mask pairing & SHA-256 duplicates, and generate the exact same seeded `80 / 10 / 10` split used in v1 (`seed=42`) so v1 vs v2 metrics are apples-to-apples comparable.
- **Root-Cause TLS Fix**: `datasets.simula.no` serves leaf `*.simula.no` signed by `Sectigo Public Server Authentication CA DV R36` without bundling that intermediate CA in its TLS handshake. Linux OpenSSL in Colab does not perform automatic AIA chasing, causing `SSL: CERTIFICATE_VERIFY_FAILED`. We load the official Sectigo R36 AIA intermediate into `certifi` under strict `CERT_REQUIRED` and pin the verified SHA-256 checksum (`03b30e21d584e04f...`).
- **Verification**: Confirms `valid_unique_pairs == 1000`, `duplicate_count == 0`, `train: 800 / val: 100 / test: 100`.""",
        ),
        cell(
            "code",
            """KVASIR_URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
SECTIGO_R36_AIA_URL = "http://crt.sectigo.com/SectigoPublicServerAuthenticationCADVR36.crt"
EXPECTED_ZIP_SHA256 = "03b30e21d584e04facf49397a2576738fd626815771afbbf788f74a7153478f7"

DATA_DIR = Path("data")
OUT_DIR = Path("artifacts/colab_run_v2")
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

images_dir, masks_dir = dataset_root / "images", dataset_root / "masks"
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

rng = random.Random(CFG["seed"])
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
    "seed": CFG["seed"],
    "split_strategy": "deterministic_seeded_80_10_10_deduped",
    "patient_id_available": False,
    "total_images_found": len(image_files),
    "valid_unique_pairs": n_total,
    "duplicate_count": dup_count,
    "missing_mask_count": missing_count,
    "size_mismatch_count": mismatch_count,
    "split_counts": {k: len(v) for k, v in splits.items()},
}
print("Dataset Audit:", json.dumps(audit, indent=2))""",
        ),
        cell(
            "markdown",
            """---
## Section 4 — Endoscopy-Specific Augmentation Pipeline & Visual Sanity Check

- **Objective**: Construct a domain-calibrated `352 × 352` augmentation pipeline tailored to colonoscopy imagery and visually inspect 3 augmented training samples before training.
- **ML Rationale**:
  - `CLAHE`: Enhances subtle vascular and mucosal texture contrast around flat polyps.
  - `RandomRotate90`, `HorizontalFlip`, `VerticalFlip`, `Affine`: Colonoscopy cameras rotate freely inside the lumen.
  - `HueSaturationValue` & `RandomBrightnessContrast`: Models light-source distance and mucosal hemoglobin illumination changes.
  - `CoarseDropout`: Simulates specular reflections, water droplets, and biopsy forceps occlusions.
- **Verification**: Plots 3 augmented image/mask pairs and verifies tensor shapes `(3, 352, 352)` and `(1, 352, 352)`.""",
        ),
        cell(
            "code",
            """IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

class KvasirSegDatasetV2(Dataset):
    def __init__(self, items, image_size, is_train):
        self.items = items
        if is_train:
            self.transform = A.Compose([
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(scale=(0.85, 1.15), translate_percent=(-0.06, 0.06), rotate=(-25, 25), p=0.6),
                A.CLAHE(clip_limit=2.0, p=0.35),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
                A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=18, val_shift_limit=15, p=0.35),
                A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(12, 36), hole_width_range=(12, 36), p=0.25),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        else:
            self.transform = A.Compose([
                A.Resize(image_size, image_size),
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

train_ds = KvasirSegDatasetV2(splits["train"], CFG["image_size"], is_train=True)
val_ds = KvasirSegDatasetV2(splits["val"], CFG["image_size"], is_train=False)
test_ds = KvasirSegDatasetV2(splits["test"], CFG["image_size"], is_train=False)

fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
mean_arr, std_arr = np.array(IMAGENET_MEAN), np.array(IMAGENET_STD)
for i in range(3):
    img_t, msk_t = train_ds[i]
    vis = np.clip(img_t.permute(1, 2, 0).numpy() * std_arr + mean_arr, 0, 1)
    axes[0, i].imshow(vis); axes[0, i].set_title(f"Augmented Sample {i+1}"); axes[0, i].axis("off")
    axes[1, i].imshow(msk_t[0].numpy(), cmap="Blues"); axes[1, i].set_title("Paired Binary Mask"); axes[1, i].axis("off")
plt.tight_layout(); plt.show()
print("Sanity tensor shapes:", tuple(img_t.shape), tuple(msk_t.shape))""",
        ),
        cell(
            "markdown",
            """---
## Section 5 — Architecture (`FPN + MiT-B2`), PraNet Structure Loss & EMA Training

- **Objective**: Train our v2 `FPN + MiT-B2` hierarchical Mix Transformer model with MC Dropout head (`p=0.15`), **PraNet/F3Net Structure Loss**, differential learning rates, linear warmup + cosine annealing, gradient clipping, and Exponential Moving Average (EMA) weights.
- **Mathematical Formulation (PraNet / F3Net Structure Loss)**:
  For binary ground-truth mask $y$, local boundary difficulty weight is computed via average pooling:
  $$w = 1 + 5 \\cdot \\left| \\text{AvgPool}_{31\\times 31}(y) - y \\right|$$
  Interior and background pixels receive $w \\approx 1$, while pixels along fuzzy polyp margins receive up to $w = 6$. The compound objective optimizes both local pixel sharpness and global topological overlap:
  $$\\mathcal{L}_{\\text{struct}} = \\mathcal{L}_{w\\text{-BCE}}(\\hat{z}, y; w) + \\mathcal{L}_{w\\text{-IoU}}(\\sigma(\\hat{z}), y; w)$$
- **Verification**: Logs epoch-by-epoch train loss, validation loss, validation Dice/IoU, and saves the best EMA checkpoint `best_kvasir_seg_fpn_mitb2.pt`.""",
        ),
        cell(
            "code",
            """class EndozoSegmentationModelV2(nn.Module):
    def __init__(self, architecture="FPN", encoder_name="mit_b2", encoder_weights="imagenet", classes=1, dropout_p=0.15, temperature=1.0):
        super().__init__()
        self.architecture = architecture
        self.encoder_name = encoder_name
        self.classes = classes
        self.dropout_p = dropout_p
        self.temperature = temperature
        self.net = smp.FPN(encoder_name=encoder_name, encoder_weights=encoder_weights, in_channels=3, classes=classes)
        self.mc_dropout = nn.Dropout2d(p=dropout_p)

    def forward(self, x):
        feats = self.net.encoder(x)
        dec = self.mc_dropout(self.net.decoder(feats))
        return self.net.segmentation_head(dec)


class PraNetStructureLoss(nn.Module):
    \"\"\"Boundary-weighted BCE + weighted IoU structure loss (Fan et al., MICCAI 2020 / Wei et al., AAAI 2020).\"\"\"
    def forward(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weit = 1.0 + 5.0 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
        wbce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
        wbce = (weit * wbce).sum(dim=(2, 3)) / (weit.sum(dim=(2, 3)) + 1e-6)

        pred = torch.sigmoid(logits)
        inter = ((pred * mask) * weit).sum(dim=(2, 3))
        union = ((pred + mask) * weit).sum(dim=(2, 3))
        wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)
        return (wbce + wiou).mean()


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for ema_p, p in zip(self.ema.parameters(), model.parameters()):
            ema_p.mul_(d).add_(p, alpha=1.0 - d)
        for ema_b, b in zip(self.ema.buffers(), model.buffers()):
            ema_b.copy_(b)


def compute_metrics_from_probs(probs: np.ndarray, targs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(np.float32)
    targs = (targs >= 0.5).astype(np.float32)
    tp = float((preds * targs).sum())
    fp = float((preds * (1.0 - targs)).sum())
    fn = float(((1.0 - preds) * targs).sum())
    eps = 1e-7
    flat_p, flat_t = probs.reshape(-1), targs.reshape(-1)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        m = (flat_p >= bins[i]) & (flat_p <= bins[i + 1] if i == 9 else flat_p < bins[i + 1])
        if m.any():
            ece += (m.sum() / flat_p.size) * abs(float(flat_t[m].mean()) - float(flat_p[m].mean()))
    return {
        "dice": round((2.0 * tp + eps) / (2.0 * tp + fp + fn + eps), 4),
        "iou": round((tp + eps) / (tp + fp + fn + eps), 4),
        "precision": round((tp + eps) / (tp + fp + eps), 4),
        "recall": round((tp + eps) / (tp + fn + eps), 4),
        "brier_score": round(float(np.mean((probs - targs) ** 2)), 4),
        "ece": round(float(ece), 4),
    }


def predict_logits(model, loader, use_tta=False):
    model.eval()
    all_logits, all_targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            if not use_tta:
                lg = model(x)
            else:
                l0 = model(x)
                l1 = torch.flip(model(torch.flip(x, dims=[3])), dims=[3])
                l2 = torch.flip(model(torch.flip(x, dims=[2])), dims=[2])
                l3 = torch.flip(model(torch.flip(x, dims=[2, 3])), dims=[2, 3])
                lg = 0.25 * (l0 + l1 + l2 + l3)
            all_logits.append(lg.cpu())
            all_targets.append(y)
    return torch.cat(all_logits, dim=0), torch.cat(all_targets, dim=0)


train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=2, pin_memory=use_amp, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=2)
test_loader = DataLoader(test_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=2)

model = EndozoSegmentationModelV2(
    architecture=CFG["architecture"],
    encoder_name=CFG["encoder_name"],
    dropout_p=CFG["dropout_p"],
).to(device)
ema = ModelEMA(model, decay=CFG["ema_decay"])
criterion = PraNetStructureLoss()

optimizer = torch.optim.AdamW([
    {"params": model.net.encoder.parameters(), "lr": CFG["encoder_lr"]},
    {"params": list(model.net.decoder.parameters()) + list(model.net.segmentation_head.parameters()), "lr": CFG["decoder_lr"]},
], weight_decay=CFG["weight_decay"])

def lr_lambda(ep):
    if ep < CFG["warmup_epochs"]:
        return float(ep + 1) / max(1, CFG["warmup_epochs"])
    progress = (ep - CFG["warmup_epochs"]) / max(1, CFG["epochs"] - CFG["warmup_epochs"])
    return 0.5 * (1.0 + math.cos(math.pi * progress))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

history = []
best_val_dice, best_epoch, no_improve = -1.0, 0, 0
ckpt_path = OUT_DIR / "best_kvasir_seg_fpn_mitb2.pt"
t0 = time.perf_counter()

for epoch in range(1, CFG["epochs"] + 1):
    model.train()
    tr_losses = []
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        ema.update(model)
        tr_losses.append(float(loss.item()))
    scheduler.step()

    eval_net = ema.ema if epoch >= 4 else model
    val_logits, val_targets = predict_logits(eval_net, val_loader, use_tta=False)
    val_loss = round(float(criterion(val_logits, val_targets).item()), 4)
    vm = compute_metrics_from_probs(torch.sigmoid(val_logits).numpy(), val_targets.numpy())
    tr_loss = round(float(np.mean(tr_losses)), 4)

    row = {
        "epoch": epoch,
        "train_loss": tr_loss,
        "val_loss": val_loss,
        "val_dice": vm["dice"],
        "val_iou": vm["iou"],
        "val_precision": vm["precision"],
        "val_recall": vm["recall"],
        "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
    }
    history.append(row)
    print(f"Epoch {epoch:02d}/{CFG['epochs']} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | val_dice={vm['dice']:.4f} | val_iou={vm['iou']:.4f}")

    if vm["dice"] > best_val_dice:
        best_val_dice, best_epoch, no_improve = vm["dice"], epoch, 0
        torch.save({
            "model_state_dict": eval_net.state_dict(),
            "architecture": CFG["architecture"],
            "encoder_name": CFG["encoder_name"],
            "classes": 1,
            "dropout_p": CFG["dropout_p"],
            "temperature": 1.0,
            "metadata": {
                "model_id": CFG["model_id"],
                "dataset": "Kvasir-SEG",
                "architecture": CFG["architecture"],
                "encoder_name": CFG["encoder_name"],
                "image_size": CFG["image_size"],
                "best_epoch": best_epoch,
                "use_tta": True,
                "val_metrics": vm,
                "seed": CFG["seed"],
            },
        }, ckpt_path)
    else:
        no_improve += 1
        if no_improve >= CFG["early_stopping_patience"]:
            print(f"Early stopping triggered at epoch {epoch}")
            break

elapsed_s = round(time.perf_counter() - t0, 2)
print(f"Training completed in {elapsed_s}s | Best Epoch: {best_epoch} | Best Val Dice: {best_val_dice:.4f}")""",
        ),
    ]
