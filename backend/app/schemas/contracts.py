from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field


RESEARCH_DISCLAIMER = (
    "Research output only — not a diagnosis. Review with qualified clinical experts."
)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    environment: str
    app_version: str
    database_connected: bool
    accelerator: str
    active_model_id: str | None
    active_model_status: Literal["ready", "checkpoint_missing", "load_error"]
    saved_analyses_count: int
    registered_models_count: int
    experiments_count: int
    disclaimer: str = RESEARCH_DISCLAIMER


class DatasetOut(BaseModel):
    id: str
    name: str
    role: str
    version: str
    source_url: str
    license_name: str
    access_status: str
    pathology_labels_available: bool
    sample_count: int
    split_strategy: str
    schema_notes: str
    audit: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime


class DatasetCreate(BaseModel):
    id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9\-_]+$")
    name: str = Field(min_length=2, max_length=128)
    role: str = Field(min_length=2, max_length=256)
    version: str = "1.0"
    source_url: str = ""
    license_name: str = "Verify upstream license"
    access_status: str = "NEEDS_ACCESS_REQUEST"
    pathology_labels_available: bool = False
    sample_count: int = 0
    split_strategy: str = "unassigned"
    schema_notes: str = ""


class ModelOut(BaseModel):
    id: str
    name: str
    version: str
    task: str
    architecture: str
    encoder: str
    dataset_id: str
    checkpoint_path: str
    checkpoint_sha256: str
    status: Literal["ready", "checkpoint_missing", "load_error"]
    supported_outputs: list[str]
    metrics: dict[str, Any]
    is_active: bool
    created_at: datetime


class ExperimentOut(BaseModel):
    id: str
    run_name: str
    model_id: str
    dataset_id: str
    modality: str
    split_strategy: str
    seed: int
    git_commit: str
    status: str
    config: dict[str, Any]
    metrics: dict[str, Any]
    history: list[dict[str, Any]]
    environment: dict[str, Any]
    created_at: datetime


class ColabReportImport(BaseModel):
    run_name: str
    model_id: str = "kvasir-seg-unet-effb0-v1"
    dataset: str = "Kvasir-SEG"
    git_commit: str = "colab-run"
    seed: int = 42
    split_strategy: str = "deterministic_seeded_80_10_10_deduped"
    environment: dict[str, Any] = Field(default_factory=dict)
    audit: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    training_summary: dict[str, Any] = Field(default_factory=dict)
    test_metrics: dict[str, Any] = Field(default_factory=dict)
    history: list[dict[str, Any]] = Field(default_factory=list)


class AnalysisOut(BaseModel):
    id: str
    filename: str
    input_sha256: str
    width: int
    height: int
    model_id: str
    model_version: str
    task: str
    status: str
    processing_ms: int
    prediction: dict[str, Any]
    uncertainty: dict[str, Any]
    morphology: dict[str, Any]
    artifacts: dict[str, str]
    notes: str
    dataset_source: str
    disclaimer: str = RESEARCH_DISCLAIMER
    created_at: datetime


class NoteUpdate(BaseModel):
    notes: str = Field(max_length=4000)


class ReportCreate(BaseModel):
    analysis_id: str
    format: Literal["pdf", "csv"] = "pdf"


class ReportOut(BaseModel):
    id: str
    analysis_id: str
    format: str
    filename: str
    download_url: str
    created_at: datetime


class AppSettingsOut(BaseModel):
    abstention_threshold: float
    default_overlay_opacity: float
    artifacts_dir: str
    active_model_id: str | None
    environment: str
    app_version: str


class AppSettingsUpdate(BaseModel):
    abstention_threshold: float | None = Field(default=None, ge=0.05, le=0.95)
    default_overlay_opacity: float | None = Field(default=None, ge=0.0, le=1.0)
