from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.errors import ProblemDetailError
from backend.app.db.database import get_db
from backend.app.db.models import AnalysisRecord, AppSettingRecord, ModelRecord, ReportRecord
from backend.app.schemas.contracts import (
    AppSettingsOut,
    AppSettingsUpdate,
    ReportCreate,
    ReportOut,
)
from backend.app.services.report_service import generate_analysis_report

router = APIRouter(prefix="/api", tags=["reports_settings"])


def _serialize_report(r: ReportRecord) -> ReportOut:
    return ReportOut(
        id=r.id,
        analysis_id=r.analysis_id,
        format=r.format,
        filename=Path(r.file_path).name,
        download_url=f"/api/reports/{r.id}/download",
        created_at=r.created_at,
    )


@router.get("/reports", response_model=list[ReportOut])
def list_reports(db: Session = Depends(get_db)) -> list[ReportOut]:
    rows = db.scalars(select(ReportRecord).order_by(desc(ReportRecord.created_at))).all()
    return [_serialize_report(r) for r in rows]


@router.post("/reports", response_model=ReportOut, status_code=201)
def create_report(payload: ReportCreate, db: Session = Depends(get_db)) -> ReportOut:
    analysis = db.get(AnalysisRecord, payload.analysis_id)
    if analysis is None:
        raise ProblemDetailError(404, "Analysis Not Found", f"Analysis '{payload.analysis_id}' does not exist.")
    rec = generate_analysis_report(db, analysis, payload.format)
    return _serialize_report(rec)


@router.get("/reports/{report_id}/download")
def download_report(report_id: str, db: Session = Depends(get_db)):
    rec = db.get(ReportRecord, report_id)
    if rec is None or not Path(rec.file_path).is_file():
        raise ProblemDetailError(404, "Report Not Found", f"Report '{report_id}' is unavailable.")
    media = "application/pdf" if rec.format == "pdf" else "text/csv"
    return FileResponse(rec.file_path, media_type=media, filename=Path(rec.file_path).name)


@router.get("/settings", response_model=AppSettingsOut)
def get_settings(db: Session = Depends(get_db)) -> AppSettingsOut:
    thresh = db.get(AppSettingRecord, "abstention_threshold")
    opacity = db.get(AppSettingRecord, "default_overlay_opacity")
    active = db.scalar(select(ModelRecord).where(ModelRecord.is_active.is_(True)))
    return AppSettingsOut(
        abstention_threshold=float(json.loads(thresh.value_json)) if thresh else settings.endozo_abstention_threshold,
        default_overlay_opacity=float(json.loads(opacity.value_json)) if opacity else settings.endozo_default_overlay_opacity,
        artifacts_dir=str(settings.artifacts_root),
        active_model_id=active.id if active else None,
        environment=settings.endozo_env,
        app_version=settings.app_version,
    )


@router.put("/settings", response_model=AppSettingsOut)
def update_settings(payload: AppSettingsUpdate, db: Session = Depends(get_db)) -> AppSettingsOut:
    updates = payload.model_dump(exclude_none=True)
    for key, val in updates.items():
        row = db.get(AppSettingRecord, key)
        if row is None:
            db.add(AppSettingRecord(key=key, value_json=json.dumps(val)))
        else:
            row.value_json = json.dumps(val)
    db.commit()
    return get_settings(db)
