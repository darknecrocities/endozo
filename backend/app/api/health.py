from __future__ import annotations

import platform
from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.database import get_db
from backend.app.db.models import AnalysisRecord, ExperimentRecord, ModelRecord
from backend.app.schemas.contracts import HealthResponse
from backend.app.services.inference_service import inference_engine
from backend.app.services.seed_service import sync_checkpoint_status

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(db: Session = Depends(get_db)) -> HealthResponse:
    active_model = db.scalar(select(ModelRecord).where(ModelRecord.is_active.is_(True)))
    if active_model is not None:
        active_model = sync_checkpoint_status(db, active_model)

    analyses_count = db.scalar(select(func.count()).select_from(AnalysisRecord)) or 0
    models_count = db.scalar(select(func.count()).select_from(ModelRecord)) or 0
    experiments_count = db.scalar(select(func.count()).select_from(ExperimentRecord)) or 0

    accel = f"{inference_engine.device.type} ({platform.machine()})"
    model_status = active_model.status if active_model else "checkpoint_missing"

    return HealthResponse(
        status="ok",
        environment=settings.endozo_env,
        app_version=settings.app_version,
        database_connected=True,
        accelerator=accel,
        active_model_id=active_model.id if active_model else None,
        active_model_status=model_status,  # type: ignore[arg-type]
        saved_analyses_count=int(analyses_count),
        registered_models_count=int(models_count),
        experiments_count=int(experiments_count),
    )
