# Endozo

**AI-Assisted Colorectal Lesion Characterization — Reproducible Medical AI Research Platform**

> **Research Limitation**: Endozo is a software-only medical AI research prototype, not a medical device or clinically validated diagnostic system. It must not be used to diagnose patients, make treatment decisions, or replace clinician judgment. Kvasir-SEG checkpoints perform polyp segmentation only (`pathology_status: "UNSUPPORTED_BY_MODEL"`).

---

## Highlights & Measured Kvasir-SEG Results

All experiments were trained on **Google Colab Tesla T4 GPU** over the exact same SHA-256 deduplicated **Kvasir-SEG** split (`800` train / `100` val / `100` test, `seed = 42`):

| Model Version | Architecture | Resolution | Test Dice | Test IoU | Precision | Recall | Brier Score | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 Baseline** | `U-Net + EfficientNet-B0` | `256 × 256` | `0.8997` | `0.8177` | `0.9031` | `0.8963` | `0.0237` | `0.0124` |
| **v2 Single-View** | `FPN + MiT-B2` + PraNet Loss + EMA | `352 × 352` | `0.9282` | `0.8661` | `0.9100` | `0.9472` | `0.0165` | `0.0115` |
| **v2 + TTA + Temp ($T^*=2.0$)** | `FPN + MiT-B2` + 4-View TTA + Calibration | `352 × 352` | **`0.9376`** | **`0.8825`** | **`0.9254`** | **`0.9501`** | **`0.0144`** | **`0.0124`** |
| **Net Improvement (v2 vs v1)** | Hierarchical Transformer + Boundary Loss | `+96 px` | **`+0.0379`** | **`+0.0648`** | **`+0.0223`** | **`+0.0538`** | **`-39.2%`** | `0.0000` |

- **Harvard-Style Research Paper (`.docx`)**: [docs/Endozo_Harvard_Research_Paper.docx](docs/Endozo_Harvard_Research_Paper.docx)
- **Full Technical ML Research Report (Markdown)**: [docs/ML_RESEARCH_REPORT.md](docs/ML_RESEARCH_REPORT.md)
- **Executable Colab v2 Research Notebook**: [notebooks/endozo_colab_kvasir_seg_pipeline.ipynb](notebooks/endozo_colab_kvasir_seg_pipeline.ipynb) (`https://colab.research.google.com/drive/1D-SbALt-_y8UVXZ3C6aGKLN0EBxa-Whj`)

---

## Live Application Interface (Cool-White Scientific UI)

### Overview & System Telemetry
Live FastAPI health, active checkpoint status, saved analyses count, and latest Colab Dice score.

![Endozo Overview](docs/screenshots/01-overview.png)

### Analyze Workspace — Segmentation Overlay & Explainability (Grad-CAM)
Interactive zoom/pan viewer with opacity control, MC Dropout + 4-view TTA calibrated confidence, pixel-space morphology descriptors, researcher notes, and one-click PDF/CSV evidence-linked report export.

![Endozo Analyze Segmentation](docs/screenshots/02-analyze-segmentation.png)

![Endozo Analyze Grad-CAM](docs/screenshots/03-analyze-gradcam.png)

### Experiments & Model Registry
Side-by-side v1 vs v2 Colab training curves (`Recharts`) and dynamic checkpoint switching without restarting the server.

![Endozo Experiments](docs/screenshots/04-experiments-v1-v2.png)

![Endozo Models](docs/screenshots/05-models.png)

---

## System Architecture

```mermaid
flowchart LR
    UI["React 19 + TypeScript + Vite<br/>Cool-White OKLCH UI"] -->|HTTP / JSON / FormData| API["FastAPI Backend<br/>Pydantic v2 + RFC 7807"]
    API --> DB[("SQLite<br/>SQLAlchemy 2.0")]
    API --> FS["Local Artifact Store<br/>uploads / masks / heatmaps / reports"]
    API --> ML["PyTorch Inference Service<br/>FPN+MiT-B2 / U-Net + MC Dropout + TTA + Grad-CAM"]
    GH["GitHub Repo<br/>code + configs + notebooks"] <--> COLAB["Google Colab Tesla T4<br/>Kvasir-SEG Audit & Training"]
    COLAB -->|Export .pt + report JSON| API
```

---

## Repository Structure

```text
endozo/
├── frontend/                  # React 19, TypeScript, Vite, Tailwind v4, TanStack Query, Zod, Recharts
├── backend/                   # FastAPI, Pydantic v2, SQLAlchemy 2.0, SQLite, ReportLab PDF/CSV
├── ml/                        # Modular PyTorch segmentation, PraNet loss, Kvasir-SEG TLS audit, Grad-CAM, morphology
├── notebooks/                 # Executable research-paper Colab v2 notebook + 00..03 modular sequence
├── docs/                      # Harvard .docx paper, ML_RESEARCH_REPORT.md, 300-DPI figures/, live screenshots/
├── scripts/                   # Notebook, figure, and Harvard paper generators
├── docker-compose.yml         # Non-root multi-stage container setup
└── .env.example               # Safe runtime configuration template
```

---

## Quick Start (Local Development)

### 1. Backend & ML Environment

```bash
cp .env.example .env
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -r backend/requirements.txt
.venv/bin/uvicorn backend.app.main:app --reload --port 8010
```

### 2. Frontend

```bash
cd frontend
npm install
VITE_API_BASE_URL=http://127.0.0.1:8010 npm run dev
```

Open `http://127.0.0.1:5173`.

### 3. Connecting Google Colab Checkpoints

1. Run [notebooks/endozo_colab_kvasir_seg_pipeline.ipynb](notebooks/endozo_colab_kvasir_seg_pipeline.ipynb) on a **Google Colab T4 GPU**.
2. Place `best_kvasir_seg_fpn_mitb2.pt` in `artifacts/checkpoints/`.
3. Import `colab_training_report_v2.json` via the **Experiments** page (**Import Colab JSON**) or `POST /api/experiments/import-colab`.

---

## Verification Commands

```bash
# Backend API, upload validation, multi-arch inference & PDF/CSV report tests
.venv/bin/pytest -v backend/tests/test_api.py

# Frontend typecheck, Vitest unit tests & production build
cd frontend && npm run typecheck && npm run test -- --run && npm run build
```
