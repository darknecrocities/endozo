from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.notebook_cells_core import build_core_cells, cell
from scripts.notebook_cells_eval import build_eval_and_paper_cells


def _notebook(cells: list[dict], gpu: bool = True) -> dict:
    meta: dict = {
        "colab": {"provenance": [], "gpuType": "T4"} if gpu else {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if gpu:
        meta["accelerator"] = "GPU"
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": meta, "cells": cells}


def write_all_notebooks(root: Path, screenshots_dir: Path | None = None) -> None:
    nb_dir = root / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)

    nb00 = _notebook(
        [
            cell("markdown", "# 00 — Endozo Google Colab Environment Check\nInspect Python, PyTorch, CUDA, T4 GPU, and package versions."),
            cell(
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
            cell("markdown", "# 01 — Kvasir-SEG Dataset Audit\nDownload Kvasir-SEG with verified Sectigo R36 TLS chain, detect SHA-256 duplicates, and generate deterministic 80/10/10 splits."),
            cell(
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
            cell("markdown", "# 02 — Preprocessing & Augmentation Sanity Check\nVerify Albumentations resizing, normalization, and binary mask thresholds."),
            cell(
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
            cell("markdown", "# 03 — Kvasir-SEG Segmentation Training Baseline\nTrain U-Net (`efficientnet-b0`) with AMP mixed precision and save checkpoint + evaluation report."),
            cell(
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

    paper_cells = build_core_cells() + build_eval_and_paper_cells(screenshots_dir=screenshots_dir)
    turnkey = _notebook(paper_cells, gpu=True)
    (nb_dir / "endozo_colab_kvasir_seg_pipeline.ipynb").write_text(json.dumps(turnkey, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Endozo Colab notebooks")
    parser.add_argument("--screenshots-dir", type=Path, default=None)
    args = parser.parse_args()
    write_all_notebooks(ROOT_DIR, screenshots_dir=args.screenshots_dir)
    print("Generated all Endozo research notebooks successfully.")
