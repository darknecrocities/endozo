from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api import analyses, health, registry, reports_settings
from backend.app.core.config import settings
from backend.app.core.errors import register_error_handlers
from backend.app.db.database import Base, SessionLocal, engine
from backend.app.services.seed_service import seed_initial_registry


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        seed_initial_registry(db)
    yield


app = FastAPI(
    title="Endozo Research API",
    version=settings.app_version,
    description="AI-Assisted Colorectal Lesion Characterization — Research Prototype API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_error_handlers(app)
app.include_router(health.router)
app.include_router(analyses.router)
app.include_router(registry.router)
app.include_router(reports_settings.router)
