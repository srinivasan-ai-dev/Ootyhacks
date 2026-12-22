"""FastAPI entry point with SQLite lifespan, CORS, and static /media serving."""

from __future__ import annotations

from contextlib import asynccontextmanager
import threading

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from canopy.api.ghost_routes import ghost_router
from canopy.api.mission_routes import mission_router
from canopy.api.routes import router as core_router
from canopy.config import DATA_DIR, ROOT_DIR
from canopy.db import init_db
from canopy.ingest.dataset_fetcher import seed_sites_and_species_catalog
from canopy.pipeline import ensure_default_taxonomic_anchors


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    seed_sites_and_species_catalog()
    ensure_default_taxonomic_anchors()

    def _warm_bg() -> None:
        try:
            from canopy.audio.embedder import ACOUSTIC_EMBEDDER
            from canopy.vision.detector import ROI_DETECTOR
            from canopy.vision.embedder import VISION_EMBEDDER

            VISION_EMBEDDER.is_ready()
            ACOUSTIC_EMBEDDER.is_ready()
            ROI_DETECTOR.is_ready()
        except Exception:
            pass

    threading.Thread(target=_warm_bg, daemon=True).start()
    yield


app = FastAPI(
    title="CANOPY-OS API",
    description="Taxonomic-Backoff Multimodal Biodiversity Discovery & Ecological Intelligence",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(core_router)
app.include_router(mission_router)
app.include_router(ghost_router)

DATA_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=str(DATA_DIR)), name="media")

FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")

