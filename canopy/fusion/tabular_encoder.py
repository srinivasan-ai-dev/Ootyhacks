"""Tabular acoustic/ecological feature encoder for raw-media-free drops."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def extract_tabular_signals(tabular_features: dict[str, Any] | None) -> dict[str, Any]:
    """Parse aliased acoustic/visual metrics from tabular CSV/JSON records."""
    if not tabular_features:
        return {"has_tabular_acoustic": False, "has_tabular_vision": False}

    low_map = {str(k).strip().lower(): v for k, v in tabular_features.items()}

    def _get_float(*keys: str) -> float | None:
        for k in keys:
            if k in low_map and low_map[k] is not None:
                try:
                    val = float(low_map[k])
                    if math.isfinite(val):
                        return val
                except (TypeError, ValueError):
                    pass
        return None

    snr_db = _get_float("snr_db", "snr", "signal_to_noise")
    ndsi = _get_float("ndsi")
    aci = _get_float("aci", "aci_norm")
    f_min = _get_float("f_min_hz", "freq_low_hz", "f_min", "min_freq")
    f_max = _get_float("f_max_hz", "freq_high_hz", "f_max", "max_freq")
    centroid = _get_float("centroid_hz", "spectral_centroid")
    duration_s = _get_float("duration_s", "duration")
    entropy = _get_float("spectral_entropy", "entropy")

    sharpness = _get_float("sharpness_score", "sharpness")
    haze = _get_float("haze_fog_index", "haze", "fog_index")
    exposure = _get_float("exposure_score", "exposure")

    s_max_override = _get_float("s_max", "similarity", "audio_sim", "vision_sim")
    ood_override = _get_float("ood_distance", "ood_dist")

    mfccs = [
        float(low_map[k])
        for k in sorted(low_map.keys())
        if k.startswith("mfcc")
        and isinstance(low_map[k], (int, float))
        and not isinstance(low_map[k], bool)
        and math.isfinite(float(low_map[k]))
    ]

    has_ac = any(v is not None for v in (snr_db, ndsi, aci, f_min, f_max, centroid)) or len(mfccs) > 0
    has_vis = any(v is not None for v in (sharpness, haze, exposure))

    return {
        "has_tabular_acoustic": has_ac,
        "has_tabular_vision": has_vis,
        "snr_db": snr_db,
        "ndsi": ndsi,
        "aci_norm": aci,
        "f_min_hz": f_min,
        "f_max_hz": f_max,
        "centroid_hz": centroid,
        "duration_s": duration_s,
        "spectral_entropy": entropy,
        "sharpness_score": sharpness,
        "haze_fog_index": haze,
        "exposure_score": exposure,
        "s_max_override": s_max_override,
        "ood_override": ood_override,
        "mfccs": mfccs,
    }


def score_species_frequency_fit(
    species_row: dict[str, Any],
    f_min_hz: float | None,
    f_max_hz: float | None,
    centroid_hz: float | None,
) -> float:
    """Compute [0, 1] acoustic frequency band overlap against species reference bounds."""
    sp_lo = species_row.get("acoustic_freq_low_hz")
    sp_hi = species_row.get("acoustic_freq_high_hz")
    if sp_lo is None or sp_hi is None:
        return 0.5
    sp_lo_f, sp_hi_f = float(sp_lo), float(sp_hi)
    if sp_hi_f <= sp_lo_f:
        return 0.5

    if f_min_hz is not None and f_max_hz is not None and f_max_hz > f_min_hz:
        inter = max(0.0, min(sp_hi_f, f_max_hz) - max(sp_lo_f, f_min_hz))
        union = max(sp_hi_f, f_max_hz) - min(sp_lo_f, f_min_hz)
        return float(np.clip(inter / max(union, 1.0), 0.0, 1.0))

    if centroid_hz is not None:
        if sp_lo_f <= centroid_hz <= sp_hi_f:
            return 0.90
        dist = min(abs(centroid_hz - sp_lo_f), abs(centroid_hz - sp_hi_f))
        return float(np.exp(-(dist**2) / (2.0 * 1200.0**2)))

    return 0.5

