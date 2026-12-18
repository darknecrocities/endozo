# Endozo — Technical ML Research Report (Harvard Format)

**Title**: Boundary-Aware Hierarchical Transformer Segmentation, Calibrated Epistemic Uncertainty, and Reproducible Endoscopic Research Systems for Colorectal Polyp Characterization  
**Date**: December 18, 2026  
**Word Document (Harvard Print Layout)**: [Endozo_Harvard_Research_Paper.docx](Endozo_Harvard_Research_Paper.docx)  
**Source Repository**: `https://github.com/darknecrocities/endozo`  
**Google Colab v2 Executable Paper**: `https://colab.research.google.com/drive/1D-SbALt-_y8UVXZ3C6aGKLN0EBxa-Whj`  
**Google Colab v1 Baseline**: `https://colab.research.google.com/drive/1pscrUcia2bTtQ_WhutZZU9ih44hQ2-co`

> **Important Research Limitation**: Endozo is a software-only medical AI research prototype, not a medical device or clinically validated diagnostic system. Kvasir-SEG provides polyp segmentation masks only and does not include clinical histology labels. Outputs must never be used to diagnose patients or guide clinical treatment.

---

## Abstract

Colorectal polyp delineation during white-light colonoscopy is complicated by low polyp-mucosa contrast, flat sessile lesions, specular glare, and fuzzy lesion margins. Using a strictly controlled, SHA-256 deduplicated **Kvasir-SEG** split (`800` train / `100` validation / `100` held-out test, `seed = 42`), we compare our v1 convolutional baseline (`U-Net + EfficientNet-B0`, `256×256`, unweighted BCE+Dice) against our proposed v2 hierarchical transformer pipeline (`FPN + MiT-B2`, `352×352`, PraNet/F3Net boundary-aware structure loss, endoscopy-specific augmentations, differential learning rates, Exponential Moving Average weights, 4-view Test-Time Augmentation, 5-pass Monte Carlo Dropout, and post-hoc Temperature Scaling $T^* = 2.0$).

On the held-out Kvasir-SEG test set (`n = 100`), **Endozo v2** improves:
- **Dice Similarity Coefficient**: `0.8997` → **`0.9376`** (`+3.79 pp`)
- **Intersection-over-Union (IoU)**: `0.8177` → **`0.8825`** (`+6.48 pp`)
- **Recall**: `0.8963` → **`0.9501`** (`+5.38 pp`)
- **Precision**: `0.9031` → **`0.9254`** (`+2.23 pp`)
- **Brier Score**: `0.0237` → **`0.0144`** (`-39.2%` probabilistic error) while maintaining tight calibration (**ECE `0.0124`**).

---

## 1. Introduction & Problem Statement

Standard convolutional encoder-decoder baselines suffer from four recurring failure modes on colonoscopy frames:
1. **Local Receptive Field Blindness**: Pure CNN encoders struggle to distinguish low-contrast or flat polyps from surrounding mucosal folds and illumination gradients.
2. **Boundary Gradient Dilution**: Unweighted pixel-wise BCE treats interior background pixels identically to ambiguous polyp-mucosa margins, softening contours.
3. **Miscalibrated Overconfidence**: Raw neural logits are overconfident near fuzzy lesion borders, preventing reliable uncertainty-based abstention.
4. **Scientific Dishonesty in Prototypes**: Many research demos fabricate clinical pathology classes or physical millimeter measurements despite lacking histological ground truth or endoscopic scale calibration.

Endozo addresses both the **ML modeling gap** (v2 transformer + structure loss + TTA + temperature calibration) and the **systems reproducibility gap** (cryptographically audited datasets, SHA-256 checkpoint provenance, live FastAPI + SQLite + Cool-White React interface, and explicit `pathology_status: "UNSUPPORTED_BY_MODEL"` guardrails).

---

## 2. Literature Landscape on Kvasir-SEG

| Published Method | Backbone / Family | Kvasir-SEG Mean Dice | Kvasir-SEG Mean IoU | Core Contribution |
| :--- | :--- | :---: | :---: | :--- |
| **PraNet** (Fan et al., 2020) | Res2Net-50 (CNN) | ~0.898 | ~0.840 | Parallel Reverse Attention + F3Net weighted structure loss |
| **HarDNet-MSEG** (Huang et al., 2021) | HarDNet-68 (CNN) | ~0.904 | ~0.848 | Real-time speed (~86 FPS) encoder-decoder |
| **Polyp-PVT** (Dong et al., 2021) | PVTv2 (Transformer) | ~0.917 | ~0.864 | Hierarchical transformer global context |
| **SegFormer B0–B4** (Xie et al., 2021) | MiT-B0..B4 (Transformer) | 0.899 – 0.946 | 0.819 – 0.899 | Positional-encoding-free hierarchical Mix Transformer |
| **Endozo v1 Baseline** (`[measured]`) | `U-Net + EfficientNet-B0` | `0.8997` | `0.8177` | Reproducible CNN + MC Dropout baseline |
| **Endozo v2 Upgrade** (`[measured]`) | `FPN + MiT-B2 + TTA + T*` | **`0.9376`** | **`0.8825`** | PraNet structure loss, EMA, 4-view TTA, Temp Scaling |

---

## 3. Proposed v2 Methodology & Mathematical Formulation

### 3.1 Hierarchical Transformer Encoder + Feature Pyramid Decoder
We replace `EfficientNet-B0` + `U-Net` with **`MiT-B2`** (Mix Vision Transformer, 4-stage hierarchical self-attention) paired with an **`FPN`** decoder (`26.1M` parameters) and a `Dropout2d(p=0.15)` stochastic layer before the segmentation head, operating at `352 × 352` resolution.

### 3.2 PraNet / F3Net Boundary-Aware Structure Loss
For binary ground-truth mask $y \in \{0,1\}^{H \times W}$ and predicted logits $z$, per-pixel boundary weight is computed via $31 \times 31$ average pooling (Wei et al., 2020; Fan et al., 2020):

$$w = 1 + 5 \cdot \left| \text{AvgPool}_{31\times 31}(y) - y \right|$$

$$\mathcal{L}_{\text{struct}}(z, y) = \mathcal{L}_{w\text{-BCE}}(z, y; w) + \mathcal{L}_{w\text{-IoU}}(\sigma(z), y; w)$$

Pixels inside homogeneous mucosa or lesion interiors carry $w \approx 1$, whereas ambiguous polyp margins receive up to $w = 6$, sharpening contour recall without sacrificing global topology.

### 3.3 Optimization, Endoscopy Augmentations, TTA & Calibration
- **Differential LR & Schedule**: Encoder LR `1e-4`, Decoder/Head LR `5e-4`, AdamW (`wd = 1e-4`), 2-epoch linear warmup + Cosine Annealing, gradient clipping `1.0`, **EMA (`decay = 0.992`)**, early stopping (`patience = 7`).
- **Endoscopy Augmentations**: `CLAHE`, `RandomBrightnessContrast`, `HueSaturationValue`, `CoarseDropout` (specular glare / biopsy tool occlusion), `RandomRotate90`, `HorizontalFlip`, `VerticalFlip`, `Affine`.
- **4-View TTA + MC Dropout + Temperature Scaling ($T^*$)**: Optimal temperature $T^* = 2.0$ is fitted on validation TTA logits by minimizing NLL (Guo et al., 2017): $\hat{p} = \sigma(z / T^*)$. At inference, 5 stochastic MC Dropout passes across 4 dihedral views yield calibrated probability maps and epistemic standard deviation $\sigma_{\text{MC}}$.

---

## 4. Dataset Governance, TLS Verification & Experimental Procedure

- **TLS Root-Cause Fix**: `datasets.simula.no` serves leaf `*.simula.no` signed by `Sectigo Public Server Authentication CA DV R36` without bundling that intermediate in its TLS handshake, causing `SSL: CERTIFICATE_VERIFY_FAILED` on Linux/Colab OpenSSL. Endozo loads the official Sectigo R36 AIA intermediate into `certifi` under strict `CERT_REQUIRED` and verifies archive SHA-256 (`03b30e21d584e04facf49397a2576738fd626815771afbbf788f74a7153478f7`).
- **Audit**: `1,000` unique image-mask pairs, `0` SHA-256 duplicates, `0` missing masks, `0` dimension mismatches.
- **Hardware**: Google Colab **Tesla T4** (`15.64 GB VRAM`, PyTorch `2.14.1+cu130`, AMP enabled). v1 trained `12` epochs in `123.03s`; v2 trained `18` epochs (best epoch `11`) in `678.11s`.

---

## 5. Quantitative & Visual Results (`[measured]`)

| Model Variant | Resolution | Test Dice | Test IoU | Precision | Recall | Brier Score | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 Baseline** (`U-Net + EffB0`) | `256 × 256` | `0.8997` | `0.8177` | `0.9031` | `0.8963` | `0.0237` | `0.0124` |
| **v2 Single-View** (`FPN + MiT-B2`) | `352 × 352` | `0.9282` | `0.8661` | `0.9100` | `0.9472` | `0.0165` | `0.0115` |
| **v2 + 4-View TTA + Temp ($T^*=2.0$)** | `352 × 352` | **`0.9376`** | **`0.8825`** | **`0.9254`** | **`0.9501`** | **`0.0144`** | **`0.0124`** |
| **Net Gain vs v1** | `+96 px` | **`+0.0379`** | **`+0.0648`** | **`+0.0223`** | **`+0.0538`** | **`-0.0093`** | `0.0000` |

![Training and Validation Loss Curves](figures/fig1_train_val_loss_v1_vs_v2.png)

![Validation Dice and IoU Progression](figures/fig2_val_dice_iou_improvement.png)

![Held-Out Test Ablation](figures/fig3_test_ablation_comparison.png)

---

## 6. Live Application Integration & Resource Links

| Resource | Purpose | Link |
| :--- | :--- | :--- |
| GitHub Repository | Source code, ML core, backend, frontend, docs | `https://github.com/darknecrocities/endozo` |
| Colab v2 Paper | `FPN + MiT-B2`, TTA, Temp Scaling, Gallery, Upload Demo | `https://colab.research.google.com/drive/1D-SbALt-_y8UVXZ3C6aGKLN0EBxa-Whj` |
| Colab v1 Baseline | `U-Net + EfficientNet-B0` baseline run | `https://colab.research.google.com/drive/1pscrUcia2bTtQ_WhutZZU9ih44hQ2-co` |
| Kvasir-SEG | Primary segmentation benchmark (1,000 pairs) | `https://datasets.simula.no/kvasir-seg/` |
| PIBAdb | Pathology-aware dataset (pending access) | `https://pubmed.ncbi.nlm.nih.gov/41863886/` |
| PICCOLO | Endoscopic appearance + clinical metadata | `https://www.biobancovasco.bioef.eus/en/Sample-and-data-e-catalog/PD177-Databases-EN.html` |
| HyperKvasir | Broader GI representation learning | `https://datasets.simula.no/hyper-kvasir/` |
| PS-NBI2K | NBI segmentation index | `https://github.com/cloneiq/Awesome-GI-Endoscopy-Datasets` |
| PolypGen | Multi-center external validation | `https://www.synapse.org/Synapse:syn26376615/wiki/613312` |

---

## 7. References (Harvard Style)

- Dong, B., Wang, W., Fan, D.-P., Li, J., Fu, H. and Shao, L. (2021) 'Polyp-PVT: Polyp Segmentation with Pyramid Vision Transformers', *CAAI Artificial Intelligence Research*, 2, p. 9150015.
- Fan, D.-P., Ji, G.-P., Zhou, T., Chen, G., Fu, H., Shen, J. and Shao, L. (2020) 'PraNet: Parallel Reverse Attention Network for Polyp Segmentation', in *MICCAI 2020*, Springer, pp. 263–273.
- Gal, Y. and Ghahramani, Z. (2016) 'Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning', *ICML 2016*, PMLR 48, pp. 1050–1059.
- Guo, C., Pleiss, G., Sun, Y. and Weinberger, K.Q. (2017) 'On Calibration of Modern Neural Networks', *ICML 2017*, PMLR 70, pp. 1321–1330.
- Huang, C.-H., Wu, H.-Y. and Lin, Y.-L. (2021) 'HarDNet-MSEG: A Simple Encoder-Decoder Polyp Segmentation Neural Network that Achieves over 0.9 Mean Dice and 86 FPS', *arXiv:2101.07172*.
- Jha, D. et al. (2020) 'Kvasir-SEG: A Segmented Polyp Dataset', in *MMM 2020*, Springer, pp. 451–462.
- Wei, J., Wang, S. and Huang, Q. (2020) 'F3Net: Fusion, Feedback and Focus for Salient Object Detection', *AAAI 2020*, 34(07), pp. 12321–12328.
- Xie, E. et al. (2021) 'SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers', *NeurIPS 2021*, 34, pp. 12077–12090.
