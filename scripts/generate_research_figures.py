from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "figures"


def generate_figures() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v1 = json.loads((ROOT / "artifacts" / "colab_training_report.json").read_text())
    v2 = json.loads((ROOT / "artifacts" / "colab_training_report_v2.json").read_text())

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )

    e1 = [r["epoch"] for r in v1["history"]]
    e2 = [r["epoch"] for r in v2["history"]]

    # Figure 1: Train & Validation Loss Curves (v1 vs v2)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)
    axes[0].plot(e1, [r["train_loss"] for r in v1["history"]], "o-", color="#1E40AF", lw=2, ms=4, label="Train Loss (BCE+Dice)")
    axes[0].plot(e1, [r["val_loss"] for r in v1["history"]], "s--", color="#64748B", lw=2, ms=4, label="Val Loss (BCE+Dice)")
    axes[0].axvline(10, color="#0284C7", ls=":", lw=1.2, label="Best Epoch (10)")
    axes[0].set_title("v1 Baseline: U-Net + EfficientNet-B0 (256×256)", fontsize=11, fontweight="bold", color="#0F172A")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].grid(True); axes[0].legend(fontsize=8.5)

    axes[1].plot(e2, [r["train_loss"] for r in v2["history"]], "o-", color="#0F766E", lw=2, ms=4, label="Train Loss (PraNet Structure)")
    axes[1].plot(e2, [r["val_loss"] for r in v2["history"]], "s--", color="#475569", lw=2, ms=4, label="Val Loss (PraNet Structure)")
    axes[1].axvline(11, color="#0284C7", ls=":", lw=1.2, label="Best Epoch (11, Early Stop @ 18)")
    axes[1].set_title("v2 Upgrade: FPN + MiT-B2 Transformer (352×352)", fontsize=11, fontweight="bold", color="#0F172A")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Structure Loss (wBCE + wIoU)"); axes[1].grid(True); axes[1].legend(fontsize=8.5)
    fig.suptitle("Training & Validation Loss Progression on Kvasir-SEG (Tesla T4 GPU)", fontsize=12.5, fontweight="bold", color="#0F172A")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_train_val_loss_v1_vs_v2.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Epoch-by-Epoch Validation Dice & IoU Improvement Line Graph
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    axes[0].plot(e1, [r["val_dice"] for r in v1["history"]], "s--", color="#64748B", lw=2, ms=4.5, label="v1 Val Dice (U-Net + EffB0)")
    axes[0].plot(e2, [r["val_dice"] for r in v2["history"]], "o-", color="#1D4ED8", lw=2.3, ms=4.5, label="v2 Val Dice (FPN + MiT-B2 + EMA)")
    axes[0].axhline(v1["test_metrics"]["dice"], color="#94A3B8", ls=":", lw=1.3, label=f"v1 Test Dice = {v1['test_metrics']['dice']:.4f}")
    axes[0].axhline(v2["test_metrics"]["dice"], color="#0284C7", ls="-.", lw=1.5, label=f"v2+TTA Test Dice = {v2['test_metrics']['dice']:.4f} (+3.79 pp)")
    axes[0].set_ylim(0.75, 0.96); axes[0].set_title("Dice Similarity Coefficient Improvement", fontsize=11, fontweight="bold", color="#0F172A")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Dice Score"); axes[0].grid(True); axes[0].legend(fontsize=8, loc="lower right")

    axes[1].plot(e1, [r["val_iou"] for r in v1["history"]], "s--", color="#64748B", lw=2, ms=4.5, label="v1 Val IoU (U-Net + EffB0)")
    axes[1].plot(e2, [r["val_iou"] for r in v2["history"]], "o-", color="#0F766E", lw=2.3, ms=4.5, label="v2 Val IoU (FPN + MiT-B2 + EMA)")
    axes[1].axhline(v1["test_metrics"]["iou"], color="#94A3B8", ls=":", lw=1.3, label=f"v1 Test IoU = {v1['test_metrics']['iou']:.4f}")
    axes[1].axhline(v2["test_metrics"]["iou"], color="#0D9488", ls="-.", lw=1.5, label=f"v2+TTA Test IoU = {v2['test_metrics']['iou']:.4f} (+6.48 pp)")
    axes[1].set_ylim(0.62, 0.92); axes[1].set_title("Intersection-over-Union (IoU) Improvement", fontsize=11, fontweight="bold", color="#0F172A")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("IoU Score"); axes[1].grid(True); axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Controlled v1 vs v2 Validation & Held-Out Test Overlap Progression (Seed = 42)", fontsize=12.5, fontweight="bold", color="#0F172A")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_val_dice_iou_improvement.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Held-Out Test Ablation Comparison (v1 vs v2 Single-View vs v2 + 4-View TTA + Temp Scaling)
    labels = ["Dice", "IoU", "Precision", "Recall"]
    v1_vals = [v1["test_metrics"][k] for k in ["dice", "iou", "precision", "recall"]]
    v2_1v = [v2["ablation_single_view"][k] for k in ["dice", "iou", "precision", "recall"]]
    v2_tta = [v2["test_metrics"][k] for k in ["dice", "iou", "precision", "recall"]]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=300)
    b1 = ax.bar(x - w, v1_vals, width=w, color="#94A3B8", label="v1 Baseline (U-Net + EffB0, 256²)")
    b2 = ax.bar(x, v2_1v, width=w, color="#3B82F6", label="v2 Single-View (FPN + MiT-B2, 352²)")
    b3 = ax.bar(x + w, v2_tta, width=w, color="#0F766E", label="v2 + 4-View TTA + Temp Scaling (T*=2.0)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.4f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylim(0.75, 1.0); ax.set_ylabel("Held-Out Test Score (n = 100)")
    ax.set_title("Held-Out Kvasir-SEG Test Set Ablation: v1 Baseline vs v2 Transformer + TTA", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax.grid(axis="y"); ax.legend(fontsize=8.5, loc="lower right")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_test_ablation_comparison.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated all 300-DPI research figures in:", OUT_DIR)


if __name__ == "__main__":
    generate_figures()
