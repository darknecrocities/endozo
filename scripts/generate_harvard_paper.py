from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
OUT_DOCX = ROOT / "docs" / "Endozo_Harvard_Research_Paper.docx"


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        run.font.name = "Georgia"
        run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)


def _add_body(doc: Document, text: str, bold_prefix: str | None = None, italic: bool = False) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.bold = True
        r0.font.name = "Georgia"
        r0.font.size = Pt(10.5)
    r = p.add_run(text)
    r.italic = italic
    r.font.name = "Georgia"
    r.font.size = Pt(10.5)
    r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)


def _add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Light Grid Accent 1"
    for c_i, h in enumerate(headers):
        cell = tbl.rows[0].cells[c_i]
        cell.text = h
        for run in cell.paragraphs[0].runs:
            run.bold = True
            run.font.name = "Georgia"
            run.font.size = Pt(9.5)
    for r_i, row in enumerate(rows, start=1):
        for c_i, val in enumerate(row):
            cell = tbl.rows[r_i].cells[c_i]
            cell.text = val
            for run in cell.paragraphs[0].runs:
                run.font.name = "Georgia"
                run.font.size = Pt(9)
    doc.add_paragraph()


def _add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.2) -> None:
    if not img_path.is_file():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(10)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.name = "Georgia"
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


def build_harvard_paper() -> None:
    v1 = json.loads((ROOT / "artifacts" / "colab_training_report.json").read_text())
    v2 = json.loads((ROOT / "artifacts" / "colab_training_report_v2.json").read_text())

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)

    # Formal Harvard Research Paper Title Block
    p_eyebrow = doc.add_paragraph()
    p_eyebrow.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_e = p_eyebrow.add_run("ENDOZO MEDICAL AI RESEARCH TECHNICAL PAPER  •  HARVARD FORMAT")
    r_e.font.name = "Georgia"; r_e.font.size = Pt(9); r_e.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_t = p_title.add_run(
        "Boundary-Aware Hierarchical Transformer Segmentation, Calibrated Epistemic Uncertainty, "
        "and Reproducible Endoscopic Research Systems for Colorectal Polyp Characterization"
    )
    r_t.bold = True; r_t.font.name = "Georgia"; r_t.font.size = Pt(16.5); r_t.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    p_meta = doc.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.paragraph_format.space_after = Pt(12)
    r_m = p_meta.add_run(
        "Endozo Research Engineering Group  |  December 18, 2026\n"
        "Repository: https://github.com/darknecrocities/endozo\n"
        "Google Colab v2 Executable Notebook: https://colab.research.google.com/drive/1D-SbALt-_y8UVXZ3C6aGKLN0EBxa-Whj\n"
        "Google Colab v1 Baseline Notebook: https://colab.research.google.com/drive/1pscrUcia2bTtQ_WhutZZU9ih44hQ2-co"
    )
    r_m.font.name = "Georgia"; r_m.font.size = Pt(9.5); r_m.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    _add_body(
        doc,
        "Endozo is a software-only medical AI research prototype, not a medical device or clinically validated diagnostic system. "
        "All outputs are strictly for academic research and must never be used to diagnose patients or guide clinical treatment.",
        bold_prefix="IMPORTANT CLINICAL RESEARCH LIMITATION: ",
        italic=True,
    )

    # Abstract
    _add_heading(doc, "Abstract", level=1)
    _add_body(
        doc,
        "Accurate delineation of colorectal polyps during white-light colonoscopy remains challenging due to low polyp-mucosa "
        "contrast, flat sessile morphology, specular illumination reflections, and ill-defined lesion margins. While convolutional "
        "encoder-decoder baselines achieve competitive macro-overlap, they struggle with long-range mucosal context and produce "
        "overconfident pixel probabilities. In this paper, we design, train, and evaluate Endozo—a reproducible, end-to-end "
        "colorectal lesion research platform pairing Google Colab Tesla T4 GPU training with a dynamic local FastAPI + SQLite + "
        "React scientific workspace. Using a strictly controlled, SHA-256 deduplicated Kvasir-SEG split (800 train / 100 val / "
        "100 test, seed = 42), we compare our v1 convolutional baseline (U-Net + EfficientNet-B0 at 256×256, unweighted BCE+Dice) "
        "against our proposed v2 hierarchical transformer pipeline (FPN + MiT-B2 at 352×352, PraNet/F3Net boundary-aware structure "
        "loss, endoscopy-specific augmentations, differential learning rates, Exponential Moving Average weights, 4-view Test-Time "
        "Augmentation, 5-pass Monte Carlo Dropout, and post-hoc Temperature Scaling T* = 2.0). On the held-out Kvasir-SEG test set, "
        "Endozo v2 improves Dice Similarity Coefficient from 0.8997 to 0.9376 (+3.79 percentage points), Intersection-over-Union "
        "from 0.8177 to 0.8825 (+6.48 percentage points), Recall from 0.8963 to 0.9501 (+5.38 percentage points), and reduces "
        "Brier Score by 39.2% (0.0237 to 0.0144) while maintaining tight probability calibration (ECE = 0.0124). All code, "
        "executable Colab notebooks, audit manifests, and live web-application workflows are documented for full reproducibility."
    )
    _add_body(
        doc,
        "Colorectal polyp segmentation; Kvasir-SEG; Mix Vision Transformer (MiT-B2); Feature Pyramid Network; PraNet structure loss; "
        "Monte Carlo Dropout; post-hoc temperature scaling; medical AI reproducibility.",
        bold_prefix="Keywords: ",
        italic=True,
    )

    # 1. Introduction
    _add_heading(doc, "1. Introduction", level=1)
    _add_body(
        doc,
        "Colorectal cancer screening relies heavily on white-light colonoscopy to localize and characterize mucosal polyps before "
        "malignant progression. However, polyp appearance varies widely in size, color, vascularity, and elevation, and flat or "
        "partially obscured lesions are easily missed or inconsistently delineated (Jha et al., 2020; Fan et al., 2020). "
        "Computer-vision research has demonstrated strong segmentation potential on public colonoscopy benchmarks, yet two systemic "
        "gaps persist between isolated academic notebooks and trustworthy scientific software: (1) reproducible training pipelines "
        "with cryptographically verified dataset integrity and honest uncertainty calibration, and (2) interactive, non-static "
        "research applications that expose pixel-space morphology, visual explanation aids, and strict clinical-scope guardrails."
    )
    _add_body(
        doc,
        "To address both gaps, we engineered Endozo as a two-tier system: (i) a reproducible PyTorch training pipeline executed on "
        "Google Colab Tesla T4 GPUs with versioned GitHub source control, and (ii) a dynamic desktop-friendly web platform "
        "(FastAPI, SQLAlchemy/SQLite, PyTorch inference, and a cool-white OKLCH React scientific interface) capable of running "
        "real-time segmentation, Monte Carlo Dropout uncertainty estimation, encoder Grad-CAM explainability, pixel-space "
        "morphology extraction, and evidence-linked PDF/CSV reporting."
    )

    # 2. Problem Statement & Clinical Constraints
    _add_heading(doc, "2. Problem Statement & Clinical Research Constraints", level=1)
    _add_body(
        doc,
        "Standard convolutional baselines (such as U-Net with EfficientNet-B0 trained under unweighted Binary Cross-Entropy and "
        "Dice loss) suffer from four concrete failure modes in endoscopic imagery: (a) local receptive fields fail to separate "
        "low-contrast polyps from distant mucosal folds; (b) uniform pixel weighting dilutes gradient signal along thin, fuzzy "
        "lesion borders where foreground/background transitions occur; (c) raw neural logits are systematically overconfident, "
        "preventing principled abstention on ambiguous frames; and (d) many prototypes fabricate clinical pathology classes or "
        "millimeter dimensions despite lacking histological ground truth or endoscopic scale calibration."
    )
    _add_body(
        doc,
        "Endozo enforces strict scientific honesty invariants: Kvasir-SEG checkpoints explicitly output pathology_status = "
        "UNSUPPORTED_BY_MODEL, all morphological measurements are strictly reported in image-space pixels (area_px, perimeter_px, "
        "circularity, aspect_ratio, Laplacian texture variance), and every UI screen and exported PDF/CSV report displays an "
        "unambiguous research-only limitation notice."
    )

    # 3. Related Work & Literature Review
    _add_heading(doc, "3. Related Work & Kvasir-SEG Benchmark Landscape", level=1)
    _add_body(
        doc,
        "Recent polyp segmentation literature on Kvasir-SEG establishes a clear progression from pure CNNs toward hierarchical "
        "transformers and boundary-weighted objectives. PraNet (Fan et al., 2020) introduced Parallel Reverse Attention paired "
        "with F3Net-style weighted BCE + weighted IoU structure loss (Wei et al., 2020), achieving ~0.898 Dice and ~0.840 IoU. "
        "HarDNet-MSEG (Huang et al., 2021) prioritized real-time inference speed (~0.904 Dice, ~0.848 IoU). Polyp-PVT "
        "(Dong et al., 2021) replaced CNN backbones with a Pyramid Vision Transformer to capture global mucosal context, lifting "
        "Kvasir-SEG Dice to ~0.917 and IoU to ~0.864. SegFormer (Xie et al., 2021) demonstrated that hierarchical Mix Vision "
        "Transformers (MiT-B0 through MiT-B4) without positional encoding interpolation generalize strongly across multi-scale "
        "resolutions, reaching 0.90–0.946 Dice when paired with boundary-aware losses and Test-Time Augmentation. For clinical "
        "trustworthiness, Gal and Ghahramani (2016) established Monte Carlo Dropout for epistemic uncertainty, while Guo et al. "
        "(2017) proved that single-parameter post-hoc Temperature Scaling dramatically reduces Expected Calibration Error (ECE) "
        "without degrading argmax segmentation boundaries."
    )

    # 4. Proposed Methodology
    _add_heading(doc, "4. Proposed Methodology & Mathematical Formulation", level=1)
    _add_body(
        doc,
        "To systematically improve upon our v1 baseline (U-Net + EfficientNet-B0 at 256×256) without exceeding Google Colab "
        "Tesla T4 VRAM (15.6 GB) or training budgets, Endozo v2 integrates six research-grounded ML upgrades:"
    )
    _add_table(
        doc,
        ["Component", "v1 Baseline", "v2 Proposed Upgrade", "Theoretical & Empirical Rationale"],
        [
            ["Encoder / Decoder", "EfficientNet-B0 / U-Net", "MiT-B2 Transformer / FPN (26.1M)", "Hierarchical self-attention captures global mucosal context and flat lesions."],
            ["Resolution", "256 × 256 px", "352 × 352 px", "Matches PraNet / Polyp-PVT benchmark scale; preserves fine lesion margins."],
            ["Loss Function", "0.5 BCE + 0.5 Dice", "PraNet Structure Loss (wBCE + wIoU)", "6× boundary pixel weighting via |AvgPool31(y) - y| sharpens fuzzy edges."],
            ["Optimization", "AdamW 3e-4, 12 ep", "Diff LR (1e-4/5e-4), Warmup+Cosine, EMA (0.992), 25 ep", "Protects pretrained transformer weights and stabilizes late-epoch minima."],
            ["Augmentations", "Flips, Affine, ColorJitter", "CLAHE, HSV, Brightness/Contrast, CoarseDropout, Rotate90", "Models mucosal illumination shifts, camera rotation, and specular glare."],
            ["Inference & Calib.", "1-view, T = 1.0", "4-View TTA + 5-pass MC Dropout + Temp Scaling (T* = 2.0)", "Reduces boundary variance (+0.94 pp Dice) and calibrates pixel confidence."],
        ],
    )
    _add_body(
        doc,
        "PraNet / F3Net Structure Loss (Wei et al., 2020; Fan et al., 2020): Given binary ground-truth mask y and predicted "
        "logits z, per-pixel boundary difficulty is defined as w = 1 + 5 · |AvgPool_31x31(y) - y|. Pixels far from edges carry "
        "weight w = 1, whereas pixels straddling ambiguous polyp margins receive up to w = 6. The joint objective minimizes "
        "L_struct = L_wBCE(z, y; w) + L_wIoU(sigmoid(z), y; w), combining local edge supervision with global structural overlap.",
        bold_prefix="Boundary-Aware Objective: ",
    )
    _add_body(
        doc,
        "Uncertainty & Calibration (Gal and Ghahramani, 2016; Guo et al., 2017): At inference, a 2D Dropout layer (p = 0.15) "
        "in the FPN decoder remains stochastic across M = 5 forward passes, each averaged across 4 dihedral TTA views (identity, "
        "HFlip, VFlip, HVFlip). Logits are scaled by optimal validation temperature T* = 2.0 minimizing validation NLL: "
        "p_cal = sigmoid(z / T*). Epistemic uncertainty is quantified by mean foreground standard deviation sigma_MC and "
        "predictive entropy H(p_cal), enabling automatic abstention when calibrated confidence falls below the configurable threshold.",
        bold_prefix="Calibrated Uncertainty: ",
    )

    # 5. Dataset Governance & TLS Fix
    _add_heading(doc, "5. Dataset Governance, TLS Verification & Audit Protocol", level=1)
    _add_body(
        doc,
        "All training and evaluation experiments were conducted on Kvasir-SEG (Jha et al., 2020), an open research dataset of "
        "1,000 white-light colonoscopy polyp images paired with expert-verified binary segmentation masks. During initial Colab "
        "execution, Python's urllib failed with SSL: CERTIFICATE_VERIFY_FAILED against datasets.simula.no. OpenSSL diagnostics "
        "revealed a server-side incomplete TLS chain: leaf *.simula.no is issued by Sectigo Public Server Authentication CA DV R36, "
        "which the server omits in its handshake. Rather than disabling TLS verification, we implemented strict CERT_REQUIRED "
        "verification by loading the official Sectigo R36 AIA intermediate certificate into certifi and pinning the exact "
        "archive SHA-256 digest (03b30e21d584e04facf49397a2576738fd626815771afbbf788f74a7153478f7)."
    )
    _add_body(
        doc,
        "Automated auditing verified 1,000 unique image-mask pairs with 0 exact SHA-256 duplicates, 0 missing masks, and 0 "
        "dimension mismatches. Both v1 and v2 used the exact same deterministic seeded split (seed = 42: 800 train, 100 validation, "
        "100 held-out test). Because Kvasir-SEG does not distribute patient/procedure IDs, Endozo documents this limitation "
        "explicitly and registers pathology-linked datasets (PIBAdb, PICCOLO) alongside HyperKvasir, PS-NBI2K, and PolypGen in "
        "SQLite with accurate access-status provenance markers."
    )

    # 6. Experimental Procedures
    _add_heading(doc, "6. Experimental Procedures & Reproducibility", level=1)
    _add_body(
        doc,
        "Both v1 and v2 experiments were executed on Google Colab Pro Tesla T4 GPUs (15.64 GB VRAM, Python 3.13.18, PyTorch "
        "2.14.1+cu130, automatic mixed precision AMP enabled). The v1 baseline trained for 12 epochs in 123.03 seconds (best epoch "
        "10, val Dice 0.8894). The v2 pipeline trained with batch size 12, gradient clipping 1.0, EMA decay 0.992, and early "
        "stopping patience 7, converging at best epoch 11 (val Dice 0.9126) and terminating cleanly at epoch 18 in 678.11 seconds "
        "(11.3 minutes). Post-hoc temperature scaling evaluated 81 candidate temperatures in [0.5, 2.5] on validation TTA logits, "
        "selecting T* = 2.0. Checkpoints were SHA-256 hashed, downloaded, and wired into the local Endozo backend (Apple M3 MPS) "
        "for live end-to-end API, Grad-CAM, morphology, and PDF/CSV verification."
    )

    # 7. Quantitative & Qualitative Results
    _add_heading(doc, "7. Quantitative & Qualitative Results", level=1)
    tm1, tm2, ab1v = v1["test_metrics"], v2["test_metrics"], v2["ablation_single_view"]
    _add_table(
        doc,
        ["Model Variant", "Resolution", "Test Dice", "Test IoU", "Precision", "Recall", "Brier Score", "ECE"],
        [
            ["v1 Baseline (U-Net + EffB0)", "256 × 256", f"{tm1['dice']:.4f}", f"{tm1['iou']:.4f}", f"{tm1['precision']:.4f}", f"{tm1['recall']:.4f}", f"{tm1['brier_score']:.4f}", f"{tm1['ece']:.4f}"],
            ["v2 Single-View (FPN + MiT-B2)", "352 × 352", f"{ab1v['dice']:.4f}", f"{ab1v['iou']:.4f}", f"{ab1v['precision']:.4f}", f"{ab1v['recall']:.4f}", f"{ab1v['brier_score']:.4f}", f"{ab1v['ece']:.4f}"],
            ["v2 + 4-View TTA + Temp (T*=2.0)", "352 × 352", f"{tm2['dice']:.4f}", f"{tm2['iou']:.4f}", f"{tm2['precision']:.4f}", f"{tm2['recall']:.4f}", f"{tm2['brier_score']:.4f}", f"{tm2['ece']:.4f}"],
            ["Net Improvement (v2+TTA vs v1)", "+96 px", f"+{tm2['dice']-tm1['dice']:.4f}", f"+{tm2['iou']-tm1['iou']:.4f}", f"+{tm2['precision']-tm1['precision']:.4f}", f"+{tm2['recall']-tm1['recall']:.4f}", f"{tm2['brier_score']-tm1['brier_score']:.4f}", f"{tm2['ece']-tm1['ece']:+.4f}"],
        ],
    )
    _add_body(
        doc,
        "The controlled ablation isolates two complementary gains: (1) upgrading the backbone, resolution, boundary-aware PraNet "
        "structure loss, endoscopy augmentations, and EMA weights accounts for +2.85 pp Dice (0.8997 to 0.9282) and +4.84 pp IoU "
        "(0.8177 to 0.8661); (2) adding 4-view dihedral Test-Time Augmentation and post-hoc Temperature Scaling contributes an "
        "additional +0.94 pp Dice (0.9282 to 0.9376), +1.64 pp IoU (0.8661 to 0.8825), and reduces Brier Score from 0.0165 to "
        "0.0144 (an overall 39.2% reduction in Brier error relative to v1). Recall jumped from 0.8963 to 0.9501 (+5.38 pp), "
        "directly addressing missed flat polyp margins."
    )

    _add_figure(doc, ROOT / "docs/figures/fig1_train_val_loss_v1_vs_v2.png", "Figure 1. Training and validation loss trajectories on Kvasir-SEG comparing v1 (BCE+Dice) and v2 (PraNet Structure Loss) on Tesla T4 GPU.")
    _add_figure(doc, ROOT / "docs/figures/fig2_val_dice_iou_improvement.png", "Figure 2. Epoch-by-epoch validation Dice and IoU curves for v1 vs v2 alongside held-out test benchmarks (+3.79 pp Dice, +6.48 pp IoU).")
    _add_figure(doc, ROOT / "docs/figures/fig3_test_ablation_comparison.png", "Figure 3. Held-out Kvasir-SEG test set ablation (n = 100) across Dice, IoU, Precision, and Recall.")

    # 8. Live System Integration, Screenshots & Links
    _add_heading(doc, "8. Live Application Integration, Visual Interface & Resource Links", level=1)
    _add_body(
        doc,
        "Both checkpoints (kvasir-seg-unet-effb0-v1 and kvasir-seg-fpn-mitb2-v2) are installed in the local Endozo application "
        "and verified live on Apple M3 MPS. On a high-resolution Kvasir-SEG frame (cju0qoxqj9q6s0835b43399p4.jpg, 1348×1070 px), "
        "Endozo v2 localized the polyp with 90.9% calibrated confidence, MC Dropout standard deviation 0.0039, pixel area "
        "425,410 px², perimeter 2,763.19 px, circularity 0.700, and clean Grad-CAM activation over the lesion."
    )
    _add_figure(doc, ROOT / "docs/screenshots/01-overview.png", "Figure 4. Endozo Overview Workspace showing live API health, active v2 checkpoint, and Latest Colab Dice (0.9376).")
    _add_figure(doc, ROOT / "docs/screenshots/02-analyze-segmentation.png", "Figure 5. Endozo Analyze Workspace (Segmentation tab) displaying live v2 polyp overlay, calibrated confidence, pixel-space morphology, and research disclaimer.")
    _add_figure(doc, ROOT / "docs/screenshots/03-analyze-gradcam.png", "Figure 6. Endozo Analyze Workspace (Explainability tab) showing encoder Grad-CAM visual aid.")
    _add_figure(doc, ROOT / "docs/screenshots/04-experiments-v1-v2.png", "Figure 7. Endozo Experiments Dashboard comparing v1 and v2 Colab training runs and live Recharts loss/Dice/IoU curves.")

    _add_table(
        doc,
        ["Resource", "Role in Endozo", "URL / Reference"],
        [
            ["GitHub Repository (Private)", "Full-stack code, ML core, configs, docs", "https://github.com/darknecrocities/endozo"],
            ["Google Colab v2 Paper", "FPN + MiT-B2 training, TTA, gallery, upload demo", "https://colab.research.google.com/drive/1D-SbALt-_y8UVXZ3C6aGKLN0EBxa-Whj"],
            ["Google Colab v1 Baseline", "U-Net + EfficientNet-B0 baseline run", "https://colab.research.google.com/drive/1pscrUcia2bTtQ_WhutZZU9ih44hQ2-co"],
            ["Kvasir-SEG Dataset", "Primary segmentation dataset (1,000 pairs)", "https://datasets.simula.no/kvasir-seg/"],
            ["PIBAdb Publication", "Pathology-aware dataset (access request)", "https://pubmed.ncbi.nlm.nih.gov/41863886/"],
            ["PICCOLO Catalog", "Endoscopic appearance + clinical metadata", "https://www.biobancovasco.bioef.eus/en/Sample-and-data-e-catalog/PD177-Databases-EN.html"],
            ["HyperKvasir Dataset", "Broader GI representation learning", "https://datasets.simula.no/hyper-kvasir/"],
            ["PS-NBI2K Index", "Narrow-Band Imaging segmentation index", "https://github.com/cloneiq/Awesome-GI-Endoscopy-Datasets"],
            ["PolypGen (Synapse)", "Multi-center external generalization benchmark", "https://www.synapse.org/Synapse:syn26376615/wiki/613312"],
        ],
    )

    # 9. Discussion & Limitations
    _add_heading(doc, "9. Discussion, Limitations & Responsible Research", level=1)
    _add_body(
        doc,
        "While Endozo v2 achieves 0.9376 Dice and 0.8825 IoU on Kvasir-SEG, three methodological boundaries must be respected "
        "before any clinical translation: (1) Kvasir-SEG lacks patient/procedure identifiers, meaning cross-center generalization "
        "must be evaluated on independent multi-center cohorts such as PolypGen; (2) Kvasir-SEG provides segmentation masks only "
        "and cannot support histological classification (adenoma vs hyperplastic vs sessile serrated) until pathology-linked "
        "datasets (PIBAdb, PICCOLO) are accessed under institutional review; and (3) pixel-space morphology cannot be converted "
        "to physical millimeters without optical scale calibration."
    )

    # 10. Conclusion & Future Work
    _add_heading(doc, "10. Conclusion & Future Work", level=1)
    _add_body(
        doc,
        "We presented Endozo, a reproducible colorectal lesion characterization research platform uniting hierarchical transformer "
        "segmentation (FPN + MiT-B2), PraNet boundary-aware structure loss, 4-view TTA, MC Dropout uncertainty, and post-hoc "
        "temperature scaling with a dynamic, non-static scientific web application. Our controlled Kvasir-SEG experiments prove "
        "substantial gains over a convolutional U-Net baseline (+3.79 pp Dice, +6.48 pp IoU, -39.2% Brier error) while upholding "
        "strict clinical-honesty guardrails. Future work will extend Endozo to patient-grouped pathology-aware multimodal fusion "
        "on PIBAdb and PICCOLO, external validation on PolypGen, and temporal video frame analysis."
    )

    # 11. References (Harvard Style)
    _add_heading(doc, "11. References (Harvard Style)", level=1)
    refs = [
        "Dong, B., Wang, W., Fan, D.-P., Li, J., Fu, H. and Shao, L. (2021) 'Polyp-PVT: Polyp Segmentation with Pyramid Vision Transformers', CAAI Artificial Intelligence Research, 2, p. 9150015.",
        "Fan, D.-P., Ji, G.-P., Zhou, T., Chen, G., Fu, H., Shen, J. and Shao, L. (2020) 'PraNet: Parallel Reverse Attention Network for Polyp Segmentation', in Medical Image Computing and Computer Assisted Intervention (MICCAI 2020). Cham: Springer, pp. 263–273.",
        "Gal, Y. and Ghahramani, Z. (2016) 'Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning', in Proceedings of the 33rd International Conference on Machine Learning (ICML 2016), PMLR 48, pp. 1050–1059.",
        "Guo, C., Pleiss, G., Sun, Y. and Weinberger, K.Q. (2017) 'On Calibration of Modern Neural Networks', in Proceedings of the 34th International Conference on Machine Learning (ICML 2017), PMLR 70, pp. 1321–1330.",
        "Huang, C.-H., Wu, H.-Y. and Lin, Y.-L. (2021) 'HarDNet-MSEG: A Simple Encoder-Decoder Polyp Segmentation Neural Network that Achieves over 0.9 Mean Dice and 86 FPS', arXiv preprint arXiv:2101.07172.",
        "Jha, D., Smedsrud, P.H., Riegler, M.A., Halvorsen, P., de Lange, T., Johansen, D. and Johansen, H.D. (2020) 'Kvasir-SEG: A Segmented Polyp Dataset', in International Conference on Multimedia Modeling (MMM 2020). Cham: Springer, pp. 451–462.",
        "Wei, J., Wang, S. and Huang, Q. (2020) 'F3Net: Fusion, Feedback and Focus for Salient Object Detection', in Proceedings of the AAAI Conference on Artificial Intelligence, 34(07), pp. 12321–12328.",
        "Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J.M. and Luo, P. (2021) 'SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers', in Advances in Neural Information Processing Systems (NeurIPS 2021), 34, pp. 12077–12090.",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.35)
        p.paragraph_format.space_after = Pt(4)
        for run in p.runs:
            run.font.name = "Georgia"
            run.font.size = Pt(9.5)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Generated Harvard Research Paper DOCX: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_harvard_paper()
