from __future__ import annotations

import hashlib
import json
import random
import shutil
import ssl
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import certifi
from PIL import Image

KVASIR_SEG_URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
SECTIGO_R36_AIA_URL = "http://crt.sectigo.com/SectigoPublicServerAuthenticationCADVR36.crt"


def _build_verified_ssl_context() -> ssl.SSLContext:
    """Build a strict CERT_REQUIRED SSL context with Sectigo R36 AIA intermediate.

    datasets.simula.no serves leaf *.simula.no signed by Sectigo Public Server
    Authentication CA DV R36 without bundling that intermediate in its TLS chain.
    Linux OpenSSL does not chase AIA automatically, so we load the official
    Sectigo R36 intermediate into certifi's trusted CA bundle.
    """
    ctx = ssl.create_default_context(cafile=certifi.where())
    try:
        with urllib.request.urlopen(SECTIGO_R36_AIA_URL, timeout=15) as resp:
            inter_pem = ssl.DER_cert_to_PEM_cert(resp.read())
        ctx.load_verify_locations(cadata=inter_pem)
    except Exception:
        pass
    return ctx


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    image_path: str
    mask_path: str
    sha256: str
    width: int
    height: int


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_kvasir_seg(target_dir: Path, url: str = KVASIR_SEG_URL) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted_root = target_dir / "Kvasir-SEG"
    if (extracted_root / "images").is_dir() and (extracted_root / "masks").is_dir():
        return extracted_root

    zip_path = target_dir / "kvasir-seg.zip"
    if not zip_path.exists():
        ctx = _build_verified_ssl_context()
        tmp_path = zip_path.with_suffix(".zip.part")
        with urllib.request.urlopen(url, context=ctx, timeout=120) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out)
        tmp_path.replace(zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    if not (extracted_root / "images").is_dir():
        raise FileNotFoundError(f"Expected images/ directory under {extracted_root}")
    return extracted_root


def audit_and_split_kvasir(
    dataset_root: Path,
    output_dir: Path,
    seed: int = 42,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> dict[str, Any]:
    images_dir = dataset_root / "images"
    masks_dir = dataset_root / "masks"
    image_files = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    records: list[SampleRecord] = []
    seen_hashes: dict[str, str] = {}
    duplicates: list[dict[str, str]] = []
    missing_masks: list[str] = []
    size_mismatches: list[str] = []

    for img_path in image_files:
        mask_path = masks_dir / img_path.name
        if not mask_path.exists():
            alt = masks_dir / f"{img_path.stem}.png"
            mask_path = alt if alt.exists() else mask_path
        if not mask_path.exists():
            missing_masks.append(img_path.name)
            continue

        digest = sha256_file(img_path)
        if digest in seen_hashes:
            duplicates.append({"duplicate": img_path.name, "original": seen_hashes[digest]})
            continue
        seen_hashes[digest] = img_path.name

        with Image.open(img_path) as im, Image.open(mask_path) as mk:
            if im.size != mk.size:
                size_mismatches.append(img_path.name)
                continue
            w, h = im.size

        records.append(
            SampleRecord(
                sample_id=img_path.stem,
                image_path=str(img_path.resolve()),
                mask_path=str(mask_path.resolve()),
                sha256=digest,
                width=w,
                height=h,
            )
        )

    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)

    total = len(shuffled)
    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)

    splits = {
        "train": [asdict(r) for r in shuffled[:n_train]],
        "val": [asdict(r) for r in shuffled[n_train : n_train + n_val]],
        "test": [asdict(r) for r in shuffled[n_train + n_val :]],
    }

    summary = {
        "dataset": "Kvasir-SEG",
        "seed": seed,
        "split_strategy": "deterministic_seeded_80_10_10_deduped",
        "patient_id_available": False,
        "patient_grouping_note": (
            "Kvasir-SEG does not include patient/procedure identifiers; "
            "exact SHA-256 deduplication is applied prior to seeded splitting."
        ),
        "total_images_found": len(image_files),
        "valid_unique_pairs": total,
        "duplicate_count": len(duplicates),
        "missing_mask_count": len(missing_masks),
        "size_mismatch_count": len(size_mismatches),
        "split_counts": {k: len(v) for k, v in splits.items()},
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    (output_dir / "splits.json").write_text(json.dumps(splits, indent=2))
    return summary
