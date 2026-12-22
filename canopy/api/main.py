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

# Mount only safe static media subdirectories (never expose canopy.db, adaption_work/, midnight_drop/, or cache/batches/).
SAFE_MEDIA_MOUNTS = (
    ("/media/raw", DATA_DIR / "raw"),
    ("/media/stress_test", DATA_DIR / "stress_test"),
    ("/media/cache/spectrograms", DATA_DIR / "cache" / "spectrograms"),
    ("/media/cache/annotated", DATA_DIR / "cache" / "annotated"),
    ("/media/cache/dehazed", DATA_DIR / "cache" / "dehazed"),
    ("/media/cache/uploads", DATA_DIR / "cache" / "uploads"),
    ("/media/cache/renders", DATA_DIR / "cache" / "renders"),
)
for _mount_url, _mount_dir in SAFE_MEDIA_MOUNTS:
    _mount_dir.mkdir(parents=True, exist_ok=True)
    app.mount(_mount_url, StaticFiles(directory=str(_mount_dir)), name=_mount_url.strip("/").replace("/", "_"))

FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")

