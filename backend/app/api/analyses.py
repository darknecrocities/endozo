from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.app.core.errors import ProblemDetailError
from backend.app.db.database import get_db
from backend.app.db.models import AnalysisRecord, ModelRecord
from backend.app.schemas.contracts import AnalysisOut, NoteUpdate
from backend.app.services.inference_service import inference_engine
from backend.app.services.seed_service import sync_checkpoint_status

router = APIRouter(prefix="/api/analyses", tags=["analyses"])


def _serialize_analysis(rec: AnalysisRecord) -> AnalysisOut:
    return AnalysisOut(
        id=rec.id,
        filename=rec.filename,
        input_sha256=rec.input_sha256,
        width=rec.width,
        height=rec.height,
        model_id=rec.model_id,
        model_version=rec.model_version,
        task=rec.task,
        status=rec.status,
        processing_ms=rec.processing_ms,
        prediction=json.loads(rec.prediction_json),
        uncertainty=json.loads(rec.uncertainty_json),
        morphology=json.loads(rec.morphology_json),
        artifacts={
            "original_url": f"/api/analyses/{rec.id}/artifacts/original",
            "mask_url": f"/api/analyses/{rec.id}/artifacts/mask",
            "overlay_url": f"/api/analyses/{rec.id}/artifacts/overlay",
            "heatmap_url": f"/api/analyses/{rec.id}/artifacts/heatmap",
        },
        notes=rec.notes,
        dataset_source=rec.dataset_source,
        created_at=rec.created_at,
    )


@router.get("", response_model=list[AnalysisOut])
def list_analyses(limit: int = 50, db: Session = Depends(get_db)) -> list[AnalysisOut]:
    rows = db.scalars(select(AnalysisRecord).order_by(desc(AnalysisRecord.created_at)).limit(min(limit, 200))).all()
    return [_serialize_analysis(r) for r in rows]


@router.post("", response_model=AnalysisOut, status_code=201)
async def create_analysis(
    file: UploadFile = File(...),
    model_id: str | None = Form(default=None),
    dataset_source: str = Form(default="user_upload_deidentified"),
    db: Session = Depends(get_db),
) -> AnalysisOut:
    if model_id:
        model = db.get(ModelRecord, model_id)
    else:
        model = db.scalar(select(ModelRecord).where(ModelRecord.is_active.is_(True)))

    if model is None:
        raise ProblemDetailError(404, "Model Not Found", "No matching model version is registered.")
    model = sync_checkpoint_status(db, model)

    raw_bytes = await file.read()
    record = inference_engine.run_analysis(
        db=db,
        raw_bytes=raw_bytes,
        filename=file.filename or "upload.png",
        model_record=model,
        dataset_source=dataset_source,
    )
    return _serialize_analysis(record)


@router.get("/{analysis_id}", response_model=AnalysisOut)
def get_analysis(analysis_id: str, db: Session = Depends(get_db)) -> AnalysisOut:
    rec = db.get(AnalysisRecord, analysis_id)
    if rec is None:
        raise ProblemDetailError(404, "Analysis Not Found", f"Analysis '{analysis_id}' does not exist.")
    return _serialize_analysis(rec)


@router.get("/{analysis_id}/artifacts/{kind}")
def get_analysis_artifact(
    analysis_id: str,
    kind: Literal["original", "mask", "overlay", "heatmap"],
    db: Session = Depends(get_db),
):
    rec = db.get(AnalysisRecord, analysis_id)
    if rec is None:
        raise ProblemDetailError(404, "Analysis Not Found", f"Analysis '{analysis_id}' does not exist.")
    arts = json.loads(rec.artifacts_json)
    path_str = arts.get(f"{kind}_path")
    if not path_str or not Path(path_str).is_file():
        raise ProblemDetailError(404, "Artifact Missing", f"Artifact '{kind}' not found for '{analysis_id}'.")
    return FileResponse(path_str, media_type="image/png")


@router.post("/{analysis_id}/notes", response_model=AnalysisOut)
def update_analysis_notes(
    analysis_id: str,
    payload: NoteUpdate,
    db: Session = Depends(get_db),
) -> AnalysisOut:
    rec = db.get(AnalysisRecord, analysis_id)
    if rec is None:
        raise ProblemDetailError(404, "Analysis Not Found", f"Analysis '{analysis_id}' does not exist.")
    rec.notes = payload.notes.strip()
    db.commit()
    db.refresh(rec)
    return _serialize_analysis(rec)
