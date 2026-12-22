"""Missing-safe ecological plausibility scoring & damped Bayesian prior adjustment."""

from __future__ import annotations

import json
import math
from typing import Any


def _diel_match(hour: int | None, diel_pattern: str) -> float | None:
    if hour is None:
        return None
    d = (diel_pattern or "DIURNAL").upper()
    if d == "CATHEMERAL":
        return 0.90
    if d == "DIURNAL":
        if 6 <= hour <= 18:
            return 1.0
        dist = min(abs(hour - 6), abs(hour - 18), 24 - abs(hour - 6), 24 - abs(hour - 18))
        return max(0.05, math.exp(-(dist**2) / (2 * 2.2**2)))
    if d == "NOCTURNAL":
        if hour >= 19 or hour <= 5:
            return 1.0
        dist = min(abs(hour - 19), abs(hour - 5))
        return max(0.05, math.exp(-(dist**2) / (2 * 2.0**2)))
    if d == "CREPUSCULAR":
        dist = min(abs(hour - 6), abs(hour - 18))
        return max(0.10, math.exp(-(dist**2) / (2 * 2.0**2)))
    return 0.75


def _habitat_match(obs_hab: str | None, species_habitats: list[str]) -> float | None:
    if not obs_hab or not species_habitats:
        return None
    obs_l = obs_hab.strip().lower()
    hab_lows = [h.strip().lower() for h in species_habitats if h and h.strip()]
    if not hab_lows:
        return None
    if any(obs_l == h or obs_l in h or h in obs_l for h in hab_lows):
        return 1.0
    obs_tokens = set(obs_l.replace("_", " ").replace("-", " ").split())
    best_jaccard = 0.0
    for h in hab_lows:
        ht = set(h.replace("_", " ").replace("-", " ").split())
        if obs_tokens and ht:
            j = len(obs_tokens & ht) / max(1, len(obs_tokens | ht))
            best_jaccard = max(best_jaccard, j)
    if best_jaccard >= 0.30:
        return 0.60
    return 0.12


def _elevation_match(elev_m: float | None, e_min: float, e_max: float) -> float | None:
    if elev_m is None:
        return None
    if e_min <= elev_m <= e_max:
        return 1.0
    delta = (e_min - elev_m) if elev_m < e_min else (elev_m - e_max)
    return max(0.03, math.exp(-(delta**2) / (2.0 * 320.0**2)))


def compute_ecological_plausibility(
    species_row: dict[str, Any],
    elevation_m: float | None = None,
    habitat: str | None = None,
    captured_hour: int | None = None,
    imputed_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Evaluate species plausibility strictly over non-imputed, observed metadata fields.
    If all metadata fields were absent/fallback-imputed, skips plausibility gracefully (0.75 neutral).
    """
    imp = imputed_fields or {}
    # If a value came only from generic global fallback (not real site measurement), treat as missing for strict check
    eff_elev = None if "nilgiri_median_fallback" in str(imp.get("elevation_m", "")) else elevation_m
    eff_hab = None if "nilgiri_default_habitat" in str(imp.get("habitat", "")) else habitat
    eff_hour = None if "fallback_noon" in str(imp.get("captured_at", "")) else captured_hour

    hab_list_raw = species_row.get("habitats_json") or "[]"
    hab_list = json.loads(hab_list_raw) if isinstance(hab_list_raw, str) else list(hab_list_raw)

    e_score = _elevation_match(
        eff_elev,
        float(species_row.get("elevation_min_m", 0.0)),
        float(species_row.get("elevation_max_m", 2700.0)),
    )
    h_score = _habitat_match(eff_hab, hab_list)
    d_score = _diel_match(eff_hour, str(species_row.get("diel_pattern", "DIURNAL")))

    components: list[tuple[str, float, float]] = []
    if e_score is not None:
        components.append(("elev_score", 0.40, e_score))
    if h_score is not None:
        components.append(("habitat_score", 0.35, h_score))
    if d_score is not None:
        components.append(("diel_score", 0.25, d_score))

    if not components:
        return {
            "eco_plausibility": 0.75,
            "metadata_skipped": True,
            "reason": "Metadata unavailable — plausibility check skipped",
            "breakdown": {},
        }

    w_sum = sum(w for _, w, _ in components)
    p_e = sum(w * val for _, w, val in components) / max(w_sum, 1e-9)
    breakdown = {name: round(val, 4) for name, _, val in components}
    return {
        "eco_plausibility": round(float(p_e), 4),
        "metadata_skipped": False,
        "reason": None,
        "breakdown": breakdown,
    }


def apply_damped_bayesian_prior(
    sensory_logits: dict[str, float],
    eco_scores: dict[str, float],
    lam: float = 0.25,
    eps: float = 0.05,
) -> dict[str, float]:
    """Mac Aodha damped log-prior adjustment so ecological metadata softly refines sensory logits."""
    adjusted: dict[str, float] = {}
    for taxon_id, logit in sensory_logits.items():
        p_e = max(0.0, min(1.0, float(eco_scores.get(taxon_id, 0.75))))
        adjusted[taxon_id] = float(logit + lam * math.log(eps + (1.0 - eps) * p_e))
    return adjusted

