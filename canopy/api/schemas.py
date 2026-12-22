"""Pydantic v2 API contracts for CANOPY-OS."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class GateStatus(str, Enum):
    KNOWN_SPECIES = "KNOWN_SPECIES"
    UNFAMILIAR_BIOLOGICAL = "UNFAMILIAR_BIOLOGICAL"
    NOISE_ARTEFACT = "NOISE_ARTEFACT"
    AMBIGUOUS = "AMBIGUOUS"


class GateSubstatus(str, Enum):
    NONE = "NONE"
    KNOWN_WITH_ECOLOGICAL_ANOMALY = "KNOWN_WITH_ECOLOGICAL_ANOMALY"
    ANTHROPOGENIC_THREAT = "ANTHROPOGENIC_THREAT"
    CLEAN_CO_OCCURRENCE = "CLEAN_CO_OCCURRENCE"
    ASYMMETRIC_DEGRADATION = "ASYMMETRIC_DEGRADATION"


class ModalityMode(str, Enum):
    MULTIMODAL = "MULTIMODAL"
    AUDIO_ONLY = "AUDIO_ONLY"
    IMAGE_ONLY = "IMAGE_ONLY"
    TABULAR_ONLY = "TABULAR_ONLY"


class ModelReadiness(BaseModel):
    bioclip: bool
    yamnet_onnx: bool
    birdnet_onnx: bool = False
    roi_detector: bool
    ssl_adapter: bool = True
    sqlite_db: bool


class HealthResponse(BaseModel):
    status: Literal["OK", "DEGRADED"]
    offline_mode: bool
    frozen_eval_mode: bool
    models: ModelReadiness
    active_species_prototypes: int
    active_taxonomic_anchors: int
    observation_count: int
    cache_size_mb: float
    uptime_s: float


class ReclusterRequest(BaseModel):
    include_gates: list[GateStatus] = [
        GateStatus.UNFAMILIAR_BIOLOGICAL,
        GateStatus.AMBIGUOUS,
    ]
    run_ssl_adaptation: bool = False
    min_cluster_size: int = Field(default=3, ge=2, le=20)
    time_link_window_min: int = Field(default=30, ge=5, le=240)


class EvalRunRequest(BaseModel):
    eval_scope: Literal["PHASE1_VALIDATION", "STRESS_ABLATION", "MIDNIGHT_DROP"] = "PHASE1_VALIDATION"
    include_stress_ablation: bool = True


class EvaluateDropRequest(BaseModel):
    drop_name: str = "12am_eval_drop"
    input_mode: Literal["TEXT_QUESTION", "TABULAR_ROWS", "MEDIA_BUNDLE", "MIXED_DROP"] = "TABULAR_ROWS"
    rows: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []
    column_mapping: dict[str, str] = {}
    persist_to_db: bool = True
    run_discovery_clustering: bool = True


class MissionSolveRequest(BaseModel):
    mission_code: str = "12AM_QUEST"
    task_type: Literal["QUESTION_SOLVE", "ECOLOGICAL_ADJUDICATION", "THREAT_TRIAGE", "CUSTOM_PLUGIN"] = "QUESTION_SOLVE"
    title: str | None = None
    question_text: str = Field(..., min_length=3)
    context_records: list[dict[str, Any]] = []
    referenced_obs_ids: list[str] = []
    allow_online_adaption_reasoning: bool = True
    plugin_params: dict[str, Any] = {}

    @model_validator(mode="after")
    def strip_text(self) -> "MissionSolveRequest":
        self.question_text = self.question_text.strip()
        return self


class MissionPluginSpec(BaseModel):
    plugin_id: str
    label: str
    task_type: Literal["QUESTION_SOLVE", "ECOLOGICAL_ADJUDICATION", "THREAT_TRIAGE", "CUSTOM_PLUGIN"]
    description: str
    input_fields: list[dict[str, Any]] = []
    default_prompt_template: str = ""


class RegisterPrototypeRequest(BaseModel):
    taxon_id: str = Field(..., pattern=r"^[A-Za-z0-9_\-]+$")
    scientific_name: str
    common_name: str
    taxonomic_order: str
    taxonomic_family: str
    taxonomic_genus: str
    elevation_min_m: float = 0.0
    elevation_max_m: float = 2700.0
    habitats: list[str] = ["Shola Montane Forest"]
    diel_pattern: Literal["DIURNAL", "NOCTURNAL", "CREPUSCULAR", "CATHEMERAL"] = "DIURNAL"
    is_threat_class: bool = False
    text_prompt_for_bioclip: str | None = None
    source_obs_id: str | None = None

