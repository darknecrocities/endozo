from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    endozo_env: str = "research"
    endozo_db_url: str = "sqlite:///./artifacts/endozo.db"
    endozo_artifacts_dir: str = "./artifacts"
    endozo_active_model_id: str = "kvasir-seg-unet-effb0-v1"
    endozo_abstention_threshold: float = 0.55
    endozo_default_overlay_opacity: float = 0.45
    endozo_cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    endozo_max_upload_mb: int = 20
    app_version: str = "1.0.0-research"

    @property
    def artifacts_root(self) -> Path:
        root = Path(self.endozo_artifacts_dir).resolve()
        for sub in ("uploads", "derived", "checkpoints", "reports"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        return root

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.endozo_cors_origins.split(",") if o.strip()]


settings = Settings()
