"""Centralized configuration, paths, thresholds, and runtime freeze guards."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env", override=False)

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
MANIFESTS_DIR = DATA_DIR / "manifests"
ADAPTION_RECEIPTS_DIR = DATA_DIR / "adaption_receipts"
ADAPTION_WORK_DIR = DATA_DIR / "adaption_work"
STRESS_TEST_DIR = DATA_DIR / "stress_test"
MIDNIGHT_DROP_DIR = DATA_DIR / "midnight_drop"
MODELS_CACHE_DIR = ROOT_DIR / "models_cache"
DOCS_DIR = ROOT_DIR / "docs"
DB_PATH = DATA_DIR / "canopy.db"

for _d in (
    DATA_DIR,
    RAW_DATA_DIR,
    CACHE_DIR,
    MANIFESTS_DIR,
    ADAPTION_RECEIPTS_DIR,
    ADAPTION_WORK_DIR,
    STRESS_TEST_DIR,
    MIDNIGHT_DROP_DIR,
    MODELS_CACHE_DIR,
    DOCS_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass
class CanopyConfig:
    """Calibrated thresholds and runtime toggles for CANOPY-OS."""

    # Open-Set & Conformal Thresholds (calibrated on known_val, never on 12 AM eval data)
    tau_known: float = 0.72
    tau_novel: float = 0.54
    delta_margin: float = 0.08
    conformal_alpha: float = 0.05
    conformal_qhat: float = 0.55
    d_95_ood: float = 2.45
    tau_eco: float = 0.30
    tau_order_backoff: float = 0.22
    tau_family_backoff: float = 0.26
    tau_genus_backoff: float = 0.30

    # Modality & Audio DSP Settings
    sr_dsp_cap: int = 44100
    sr_yamnet: int = 16000
    sr_birdnet: int = 48000
    snr_floor_db: float = 2.0
    ndsi_noise_floor: float = -0.35
    aci_noise_floor: float = 0.12
    bio_purity_floor: float = 0.52

    # Vision Quality & CLAHE Settings
    vision_work_max_edge: int = 640
    clahe_clip_limit: float = 2.5
    haze_trigger_threshold: float = 0.55
    roi_max_count: int = 6
    roi_conf_threshold: float = 0.25

    # SSL Discovery & HDBSCAN Settings
    ssl_gamma: float = 0.50
    hdbscan_min_cluster_size: int = 3
    hdbscan_min_samples: int = 2
    cross_modal_window_min: int = 30

    # Default Priority Weights (user-tunable via Priority Queue sliders)
    priority_weights: dict[str, float] = field(
        default_factory=lambda: {
            "n_novel": 0.30,
            "r_cluster": 0.25,
            "q_purity": 0.20,
            "e_surprise": 0.15,
            "c_endemic_conflict": 0.10,
        }
    )

    # Runtime Safety Flags
    eval_frozen_mode: bool = field(
        default_factory=lambda: os.getenv("CANOPY_EVAL_FROZEN", "0") == "1"
    )
    offline_mode: bool = field(
        default_factory=lambda: os.getenv("CANOPY_OFFLINE_MODE", "0") == "1"
    )
    model_version: str = "canopy-v1.0"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def state_checksum(self) -> str:
        """Compute deterministic SHA-256 over calibration thresholds & frozen model artifacts."""
        cfg_dict = self.to_dict()
        cfg_dict.pop("eval_frozen_mode", None)
        cfg_dict.pop("offline_mode", None)
        payload = json.dumps(cfg_dict, sort_keys=True).encode("utf-8")
        h = hashlib.sha256(payload)
        for fname in ("ssl_projector.pt", "calibrator.json", "frozen_manifest.json"):
            fpath = MODELS_CACHE_DIR / fname
            if fpath.exists():
                h.update(fpath.read_bytes())
        return h.hexdigest()


CONFIG = CanopyConfig()


def get_adaption_key(role: str = "default") -> str | None:
    """Retrieve authorized Adaption API key by workflow role without exposing it."""
    role_map = {
        "data": os.getenv("ADAPTION_KEY_DATA") or os.getenv("ADAPTION_API_KEY"),
        "train": os.getenv("ADAPTION_KEY_TRAIN") or os.getenv("ADAPTION_API_KEY"),
        "reserve": os.getenv("ADAPTION_KEY_RESERVE") or os.getenv("ADAPTION_KEY_TRAIN") or os.getenv("ADAPTION_API_KEY"),
        "default": os.getenv("ADAPTION_API_KEY") or os.getenv("ADAPTION_KEY_DATA"),
    }
    key = role_map.get(role, role_map["default"])
    if not key or "your_" in key:
        return None
    return key.strip()

