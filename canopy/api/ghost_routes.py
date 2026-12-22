"""REST API endpoints for Mission 02 12th-Hour Bonus: The Ghost Population."""

from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from canopy.ghost.cleaner import load_and_clean_ghost_data
from canopy.ghost.optimizer import optimize_verification_sites
from canopy.ghost.runner import (
    GHOST_SITE_WAVE_CSV,
    load_cached_ghost_summary,
    run_ghost_population_pipeline,
)

ghost_router = APIRouter(prefix="/api/ghost", tags=["ghost-population"])


class GhostOptimizeRequest(BaseModel):
    budget: int = Field(default=30, ge=6, le=120)
    min_per_region: int = Field(default=2, ge=1, le=10)
    w_uncertainty: float = Field(default=0.40, ge=0.0, le=1.0)
    w_local_loss: float = Field(default=0.35, ge=0.0, le=1.0)
    w_bias_gap: float = Field(default=0.25, ge=0.0, le=1.0)
    blind_only: bool = True


@ghost_router.get("/summary")
def api_ghost_summary() -> dict[str, Any]:
    cached = load_cached_ghost_summary()
    if cached is not None:
        return cached
    try:
        return run_ghost_population_pipeline(persist_outputs=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ghost Population pipeline failed: {exc}") from exc


@ghost_router.post("/run")
def api_ghost_run() -> dict[str, Any]:
    try:
        return run_ghost_population_pipeline(persist_outputs=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ghost Population pipeline failed: {exc}") from exc


@ghost_router.post("/optimize")
def api_ghost_optimize(req: GhostOptimizeRequest) -> dict[str, Any]:
    if not GHOST_SITE_WAVE_CSV.exists():
        run_ghost_population_pipeline(persist_outputs=True)
    try:
        sw_df = pd.read_csv(GHOST_SITE_WAVE_CSV)
        cleaned = load_and_clean_ghost_data()
        return optimize_verification_sites(
            sw_df,
            cleaned["sites"],
            cleaned["species"],
            budget=req.budget,
            min_per_region=req.min_per_region,
            w_uncertainty=req.w_uncertainty,
            w_local_loss=req.w_local_loss,
            w_bias_gap=req.w_bias_gap,
            blind_only=req.blind_only,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"MILP optimization failed: {exc}") from exc
