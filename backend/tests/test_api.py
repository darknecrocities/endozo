from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.db.database import Base, SessionLocal, engine
from backend.app.db.models import ModelRecord
from backend.app.main import app
from backend.app.services.seed_service import seed_initial_registry
from ml.src.models.segmentation import EndozoSegmentationModel, save_checkpoint


@pytest.fixture(scope="module")
def client():
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        seed_initial_registry(db)
    with TestClient(app) as c:
        yield c


def _sample_png_bytes() -> bytes:
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[32:96, 32:96] = [190, 95, 85]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_registry(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["database_connected"] is True
    assert "not a diagnosis" in body["disclaimer"].lower()

    ds = client.get("/api/datasets")
    assert ds.status_code == 200
    names = {d["name"] for d in ds.json()}
    assert {"Kvasir-SEG", "PIBAdb", "PICCOLO", "PolypGen"}.issubset(names)

    models = client.get("/api/models")
    assert models.status_code == 200
    assert len(models.json()) >= 1


def test_rejects_invalid_upload_format(client: TestClient) -> None:
    res = client.post(
        "/api/analyses",
        files={"file": ("not_image.txt", b"hello world", "text/plain")},
    )
    assert res.status_code in (400, 415)
    assert res.headers["content-type"].startswith("application/problem+json")


def test_settings_update_roundtrip(client: TestClient) -> None:
    upd = client.put("/api/settings", json={"abstention_threshold": 0.62, "default_overlay_opacity": 0.5})
    assert upd.status_code == 200
    assert upd.json()["abstention_threshold"] == pytest.approx(0.62)
    assert upd.json()["default_overlay_opacity"] == pytest.approx(0.5)


def test_colab_report_import(client: TestClient) -> None:
    payload = {
        "run_name": "pytest_colab_smoke",
        "model_id": "kvasir-seg-unet-effb0-v1",
        "dataset": "Kvasir-SEG",
        "seed": 42,
        "test_metrics": {"dice": 0.85, "iou": 0.76, "precision": 0.87, "recall": 0.84, "ece": 0.03},
        "history": [{"epoch": 1, "train_loss": 0.42, "val_loss": 0.35, "val_dice": 0.81, "val_iou": 0.71}],
    }
    res = client.post("/api/experiments/import-colab", json=payload)
    assert res.status_code == 201
    exp = res.json()
    assert exp["run_name"] == "pytest_colab_smoke"
    assert exp["metrics"]["dice"] == pytest.approx(0.85)


def test_inference_notes_and_report_export(client: TestClient, tmp_path: Path) -> None:
    ckpt_file = tmp_path / "unit_test_unet.pt"
    model = EndozoSegmentationModel(encoder_name="efficientnet-b0", encoder_weights=None)
    save_checkpoint(model, ckpt_file, metadata={"image_size": 128, "dataset": "Kvasir-SEG"})

    with SessionLocal() as db:
        m = db.get(ModelRecord, "kvasir-seg-unet-effb0-v1")
        assert m is not None
        prev_path = m.checkpoint_path
        m.checkpoint_path = str(ckpt_file)
        m.status = "ready"
        db.commit()

    try:
        res = client.post(
            "/api/analyses",
            files={"file": ("polyp_sample.png", _sample_png_bytes(), "image/png")},
        )
        assert res.status_code == 201
        anl = res.json()
        assert anl["prediction"]["pathology_status"] == "UNSUPPORTED_BY_MODEL"
        assert "area_px" in anl["morphology"]
        assert "calibrated_confidence" in anl["uncertainty"]

        # Verify derived artifacts are served
        for kind in ("original", "mask", "overlay", "heatmap"):
            art = client.get(f"/api/analyses/{anl['id']}/artifacts/{kind}")
            assert art.status_code == 200
            assert art.headers["content-type"] == "image/png"

        # Save researcher notes
        noted = client.post(f"/api/analyses/{anl['id']}/notes", json={"notes": "Verified segmentation mask boundary."})
        assert noted.status_code == 200
        assert noted.json()["notes"] == "Verified segmentation mask boundary."

        # Export PDF & CSV reports
        for fmt in ("pdf", "csv"):
            rpt = client.post("/api/reports", json={"analysis_id": anl["id"], "format": fmt})
            assert rpt.status_code == 201
            dl = client.get(rpt.json()["download_url"])
            assert dl.status_code == 200
            assert len(dl.content) > 100
    finally:
        with SessionLocal() as db:
            m = db.get(ModelRecord, "kvasir-seg-unet-effb0-v1")
            if m is not None:
                m.checkpoint_path = prev_path
                db.commit()
