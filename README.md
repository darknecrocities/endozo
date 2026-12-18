# Endozo

AI-Assisted Colorectal Lesion Characterization — Research Prototype.

> **Research Limitation**: Endozo is a software-only medical AI research prototype, not a medical device or a clinically validated diagnostic system. It must not be used to diagnose patients, make treatment decisions, or replace clinician judgment.

## Architecture

- `frontend/`: React + TypeScript + Vite + Tailwind CSS + Radix UI + TanStack Query + Zod + Recharts (cool-white scientific interface).
- `backend/`: FastAPI + Pydantic v2 + SQLAlchemy 2.0 + SQLite + local artifact store + live PyTorch inference and PDF/CSV report generation.
- `ml/`: Modular PyTorch training, Kvasir-SEG dataset auditing, U-Net (`efficientnet-b0`) segmentation, MC Dropout uncertainty, OpenCV pixel morphology, and Grad-CAM explainability.
- `notebooks/`: Reproducible Google Colab notebooks (`00_environment_check.ipynb` through `03_segmentation_training.ipynb` and turnkey `endozo_colab_kvasir_seg_pipeline.ipynb`).

## Local Setup

### 1. Backend & ML Environment

```bash
cp .env.example .env
uv venv .venv --python 3.13
source .venv/bin/activate
uv pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload --port 8000
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Google Colab Training Workflow

1. Open `notebooks/endozo_colab_kvasir_seg_pipeline.ipynb` in Google Colab with a **T4 GPU** runtime.
2. Run all cells to download and audit Kvasir-SEG, train U-Net (`efficientnet-b0`) with mixed precision, evaluate Dice/IoU/calibration, and generate `best_kvasir_seg_unet_effb0.pt` + `colab_training_report.json`.
3. Place the checkpoint in `artifacts/checkpoints/best_kvasir_seg_unet_effb0.pt` and import `colab_training_report.json` via the **Experiments** screen or `POST /api/experiments/import-colab`.
