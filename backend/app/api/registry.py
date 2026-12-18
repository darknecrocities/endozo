from __future__ import annotations

import json
import uuid
from pathlib import Path
from fastapi import APIRouter, Depends
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.errors import ProblemDetailError
from backend.app.db.database import get_db
from backend.app.db.models import DatasetRecord, ExperimentRecord, ModelRecord
from backend.app.schemas.contracts import (
    ColabReportImport,
    DatasetCreate,
    DatasetOut,
    ExperimentOut,
    ModelOut,
)
from backend.app.services.seed_service import sync_checkpoint_status

router = APIRouter(prefix="/api", tags=["registry"])


def _serialize_dataset(d: DatasetRecord) -> DatasetOut:
    return DatasetOut(
        id=d.id,
        name=d.name,
        role=d.role,
        version=d.version,
        source_url=d.source_url,
        license_name=d.license_name,
        access_status=d.access_status,
        pathology_labels_available=d.pathology_labels_available,
        sample_count=d.sample_count,
        split_strategy=d.split_strategy,
        schema_notes=d.schema_notes,
        audit=json.loads(d.audit_json or "{}"),
        updated_at=d.updated_at,
    )


def _serialize_model(m: ModelRecord) -> ModelOut:
    return ModelOut(
        id=m.id,
        name=m.name,
        version=m.version,
        task=m.task,
        architecture=m.architecture,
        encoder=m.encoder,
        dataset_id=m.dataset_id,
        checkpoint_path=m.checkpoint_path,
        checkpoint_sha256=m.checkpoint_sha256,
        status=m.status,  # type: ignore[arg-type]
        supported_outputs=json.loads(m.supported_outputs_json or "[]"),
        metrics=json.loads(m.metrics_json or "{}"),
        is_active=m.is_active,
        created_at=m.created_at,
    )


def _serialize_experiment(e: ExperimentRecord) -> ExperimentOut:
    return ExperimentOut(
        id=e.id,
        run_name=e.run_name,
        model_id=e.model_id,
        dataset_id=e.dataset_id,
        modality=e.modality,
        split_strategy=e.split_strategy,
        seed=e.seed,
        git_commit=e.git_commit,
        status=e.status,
        config=json.loads(e.config_json or "{}"),
        metrics=json.loads(e.metrics_json or "{}"),
        history=json.loads(e.history_json or "[]"),
        environment=json.loads(e.environment_json or "{}"),
        created_at=e.created_at,
    )


@router.get("/datasets", response_model=list[DatasetOut])
def list_datasets(db: Session = Depends(get_db)) -> list[DatasetOut]:
    rows = db.scalars(select(DatasetRecord).order_by(DatasetRecord.name)).all()
    return [_serialize_dataset(r) for r in rows]


@router.post("/datasets", response_model=DatasetOut, status_code=201)
def create_dataset(payload: DatasetCreate, db: Session = Depends(get_db)) -> DatasetOut:
    if db.get(DatasetRecord, payload.id) is not None:
        raise ProblemDetailError(409, "Dataset Exists", f"Dataset '{payload.id}' is already registered.")
    rec = DatasetRecord(**payload.model_dump())
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return _serialize_dataset(rec)


@router.get("/models", response_model=list[ModelOut])
def list_models(db: Session = Depends(get_db)) -> list[ModelOut]:
    rows = db.scalars(select(ModelRecord).order_by(desc(ModelRecord.created_at))).all()
    synced = [sync_checkpoint_status(db, m) for m in rows]
    return [_serialize_model(m) for m in synced]


@router.post("/models/{model_id}/activate", response_model=ModelOut)
def activate_model(model_id: str, db: Session = Depends(get_db)) -> ModelOut:
    target = db.get(ModelRecord, model_id)
    if target is None:
        raise ProblemDetailError(404, "Model Not Found", f"Model '{model_id}' does not exist.")
    for m in db.scalars(select(ModelRecord)).all():
        m.is_active = m.id == model_id
    db.commit()
    target = sync_checkpoint_status(db, target)
    return _serialize_model(target)


@router.get("/experiments", response_model=list[ExperimentOut])
def list_experiments(db: Session = Depends(get_db)) -> list[ExperimentOut]:
    rows = db.scalars(select(ExperimentRecord).order_by(desc(ExperimentRecord.created_at))).all()
    return [_serialize_experiment(r) for r in rows]


@router.get("/experiments/{exp_id}", response_model=ExperimentOut)
def get_experiment(exp_id: str, db: Session = Depends(get_db)) -> ExperimentOut:
    rec = db.get(ExperimentRecord, exp_id)
    if rec is None:
        raise ProblemDetailError(404, "Experiment Not Found", f"Experiment '{exp_id}' does not exist.")
    return _serialize_experiment(rec)


@router.post("/experiments/import-colab", response_model=ExperimentOut, status_code=201)
def import_colab_report(payload: ColabReportImport, db: Session = Depends(get_db)) -> ExperimentOut:
    dataset_id = payload.dataset.lower().replace(" ", "-")
    exp_id = f"exp_{uuid.uuid4().hex[:10]}"

    metrics = {**payload.test_metrics, **payload.training_summary}
    rec = ExperimentRecord(
        id=exp_id,
        run_name=payload.run_name,
        model_id=payload.model_id,
        dataset_id=dataset_id,
        modality="image_only",
        split_strategy=payload.split_strategy,
        seed=payload.seed,
        git_commit=payload.git_commit,
        status="completed",
        config_json=json.dumps(payload.config),
        metrics_json=json.dumps(metrics),
        history_json=json.dumps(payload.history),
        environment_json=json.dumps(payload.environment),
    )
    db.add(rec)

    ds = db.get(DatasetRecord, dataset_id)
    if ds is not None and payload.audit:
        ds.audit_json = json.dumps(payload.audit)
        if "valid_unique_pairs" in payload.audit:
            ds.sample_count = int(payload.audit["valid_unique_pairs"])

    model = db.get(ModelRecord, payload.model_id)
    if model is not None:
        model.metrics_json = json.dumps(metrics)
        ckpt_name = payload.training_summary.get("checkpoint_file")
        if ckpt_name:
            candidate = settings.artifacts_root / "checkpoints" / Path(ckpt_name).name
            if candidate.is_file():
                model.checkpoint_path = str(candidate)
        sync_checkpoint_status(db, model)

    db.commit()
    db.refresh(rec)
    return _serialize_experiment(rec)
