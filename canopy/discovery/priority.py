"""Inspectable Scientific Investigation Priority Scoring (0-100) with tunable weights."""

from __future__ import annotations

import math
from typing import Any

from canopy.config import CONFIG


def compute_priority_score(
    gate_status: str,
    gate_substatus: str,
    ood_distance: float,
    ood_threshold_d95: float,
    bio_purity: float,
    eco_plausibility: float,
    metadata_skipped: bool,
    cluster_member_count: int = 1,
    conservation_status: str = "LC",
    conflict_flag: bool = False,
    weights: dict[str, float] | None = None,
) -> tuple[float, dict[str, Any]]:
    """
    Compute 0-100 Scientific Investigation Priority Score cleanly from 5 inspectable terms.
    Weights can be tuned dynamically via UI sliders.
    """
    w = dict(CONFIG.priority_weights)
    if weights:
        for k, v in weights.items():
            if k in w:
                w[k] = max(0.0, float(v))
    w_total = sum(w.values()) or 1.0
    w_norm = {k: v / w_total for k, v in w.items()}

    if gate_status == "NOISE_ARTEFACT":
        if gate_substatus == "ANTHROPOGENIC_THREAT":
            # Threats (chainsaw/gunshot/vehicle) stay actionable for rangers
            return 72.0, {
                "n_novel": 0.25,
                "r_cluster": 0.40,
                "q_purity": 0.80,
                "e_surprise": 0.50,
                "c_endemic_conflict": 1.00,
                "formula_weights": w_norm,
            }
        return 4.0, {
            "n_novel": 0.0,
            "r_cluster": 0.0,
            "q_purity": round(bio_purity * 0.2, 4),
            "e_surprise": 0.0,
            "c_endemic_conflict": 0.0,
            "formula_weights": w_norm,
        }

    # 1. Novelty Distance [0..1]
    if gate_status == "UNFAMILIAR_BIOLOGICAL":
        n_novel = min(1.0, max(0.55, ood_distance / max(ood_threshold_d95 * 1.4, 1e-4)))
    elif gate_status == "AMBIGUOUS":
        n_novel = min(0.70, 0.35 + 0.35 * (ood_distance / max(ood_threshold_d95 * 1.5, 1e-4)))
    elif gate_substatus == "KNOWN_WITH_ECOLOGICAL_ANOMALY":
        n_novel = 0.45
    else:
        n_novel = 0.05

    # 2. Cluster Recurrence [0..1]
    r_cluster = 1.0 - math.exp(-max(1, cluster_member_count) / 3.0)
    if gate_status == "KNOWN_SPECIES" and gate_substatus == "NONE":
        r_cluster *= 0.20

    # 3. Bio-Signal Purity [0..1]
    q_purity = max(0.0, min(1.0, float(bio_purity)))

    # 4. Ecological Surprise [0..1]
    e_surprise = 0.15 if metadata_skipped else max(0.0, min(1.0, 1.0 - float(eco_plausibility)))

    # 5. Endemic / Conflict / Threat Multiplier [0..1]
    status_u = (conservation_status or "LC").upper()
    c_endemic = 0.85 if status_u in {"CR", "EN", "VU"} else (0.50 if status_u in {"NT"} else 0.15)
    if conflict_flag:
        c_endemic = max(c_endemic, 0.80)

    raw = 100.0 * (
        w_norm["n_novel"] * n_novel
        + w_norm["r_cluster"] * r_cluster
        + w_norm["q_purity"] * q_purity
        + w_norm["e_surprise"] * e_surprise
        + w_norm["c_endemic_conflict"] * c_endemic
    )
    score = round(max(0.0, min(100.0, raw)), 2)

    return score, {
        "n_novel": round(n_novel, 4),
        "r_cluster": round(r_cluster, 4),
        "q_purity": round(q_purity, 4),
        "e_surprise": round(e_surprise, 4),
        "c_endemic_conflict": round(c_endemic, 4),
        "formula_weights": {k: round(v, 4) for k, v in w_norm.items()},
    }

