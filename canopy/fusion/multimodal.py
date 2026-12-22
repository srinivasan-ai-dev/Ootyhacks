"""Reliability-weighted multimodal fusion, JSD conflict detection & Bayesian ecology."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from canopy.fusion.ecology import apply_damped_bayesian_prior, compute_ecological_plausibility
from canopy.fusion.tabular_encoder import score_species_frequency_fit

MU_VISION = 0.175
SIGMA_VISION = 0.045
# Stricter center for individual ROI crops so background/held-out ROIs do not false-accept as known species.
VISION_ROI_SIGMOID_CENTER = 0.21


def _sigmoid(x: float) -> float:
    x_clamped = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x_clamped))


def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    if logits.size == 0:
        return logits
    z = (logits * temp) - float(np.max(logits * temp))
    e = np.exp(np.clip(z, -30.0, 30.0))
    return (e / (float(np.sum(e)) + 1e-12)).astype(np.float32)


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Base-2 Jensen-Shannon Divergence in [0, 1]."""
    if p.size == 0 or q.size == 0 or p.size != q.size:
        return 0.0
    p_n = p / (float(np.sum(p)) + 1e-12)
    q_n = q / (float(np.sum(q)) + 1e-12)
    m = 0.5 * (p_n + q_n)
    kl_pm = float(np.sum(p_n * np.log2((p_n + 1e-12) / (m + 1e-12))))
    kl_qm = float(np.sum(q_n * np.log2((q_n + 1e-12) / (m + 1e-12))))
    return float(max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm))))


def compute_audio_reliability(
    audio_present: bool,
    snr_db: float | None,
    ndsi: float | None,
    yamnet_bio_prob: float | None,
    aci_norm: float | None,
) -> float:
    if not audio_present:
        return 0.0
    snr = 8.0 if snr_db is None else float(snr_db)
    n_idx = 0.1 if ndsi is None else float(ndsi)
    bio_p = 0.5 if yamnet_bio_prob is None else float(yamnet_bio_prob)
    aci = 0.35 if aci_norm is None else float(aci_norm)
    score = 0.24 * (snr - 5.0) + 1.6 * n_idx + 2.2 * (bio_p - 0.35) + 1.2 * (aci - 0.15)
    return round(_sigmoid(score), 4)


def compute_vision_reliability(
    image_present: bool,
    sharpness_score: float | None,
    haze_fog_index: float | None,
    roi_conf: float | None,
    exposure_score: float | None,
) -> float:
    if not image_present:
        return 0.0
    sharp = 0.5 if sharpness_score is None else float(sharpness_score)
    haze = 0.2 if haze_fog_index is None else float(haze_fog_index)
    roi = 0.5 if roi_conf is None else float(roi_conf)
    exp = 0.7 if exposure_score is None else float(exposure_score)
    score = 2.8 * (sharp - 0.35) - 3.0 * (haze - 0.35) + 2.2 * (roi - 0.35) + 1.2 * (exp - 0.50)
    return round(_sigmoid(score), 4)


def fuse_modalities(
    species_rows: list[dict[str, Any]],
    audio_emb: np.ndarray | None,
    vision_emb: np.ndarray | None,
    audio_protos: np.ndarray | None,
    vision_protos: np.ndarray | None,
    alpha_a: float,
    alpha_v: float,
    metadata: dict[str, Any],
    birdnet_preds: list[dict[str, Any]] | None = None,
    tabular_signals: dict[str, Any] | None = None,
    calibration: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Combine acoustic, visual, and ecological evidence with JSD conflict resolution
    and missing-modality safety.
    """
    n_sp = len(species_rows)
    if n_sp == 0:
        return {
            "modality_mode": "MULTIMODAL",
            "alpha_a": alpha_a,
            "alpha_v": alpha_v,
            "s_max": 0.0,
            "s_second": 0.0,
            "margin": 0.0,
            "free_energy": 0.0,
            "modal_divergence": 0.0,
            "conflict_flag": False,
            "conflict_type": "NONE",
            "conflict_reason": None,
            "top_candidates": [],
            "probs": np.zeros(0, dtype=np.float32),
            "eco_best": {"eco_plausibility": 0.75, "metadata_skipped": True, "breakdown": {}},
        }

    cal = calibration or {}
    mu_v = float(cal.get("mu_vision", MU_VISION))
    sig_v = float(cal.get("sigma_vision", SIGMA_VISION))
    mu_a = float(cal.get("mu_audio", 0.42))
    sig_a = float(cal.get("sigma_audio", 0.14))
    temp_v = float(cal.get("temp_vision", 16.0))
    temp_a = float(cal.get("temp_audio", 10.0))

    has_a = audio_emb is not None and audio_protos is not None and alpha_a > 0.0
    has_v = vision_emb is not None and vision_protos is not None and alpha_v > 0.0
    has_tab_ac = bool(tabular_signals and tabular_signals.get("has_tabular_acoustic") and not has_a)

    if has_a and has_v:
        modality_mode = "MULTIMODAL"
    elif has_a:
        modality_mode = "AUDIO_ONLY"
    elif has_v:
        modality_mode = "IMAGE_ONLY"
    else:
        modality_mode = "TABULAR_ONLY"

    # Compute raw cosines & calibrated affinities per modality
    raw_cos_a = np.zeros(n_sp, dtype=np.float32)
    aff_a = np.zeros(n_sp, dtype=np.float32)
    audio_valid_mask = np.zeros(n_sp, dtype=bool)
    has_a_evidence = False
    if has_a and audio_emb is not None and audio_protos is not None:
        audio_proto_norms = np.linalg.norm(audio_protos, axis=1)
        audio_valid_mask = audio_proto_norms > 1e-6
        if np.any(audio_valid_mask):
            raw_cos_a[audio_valid_mask] = (audio_protos[audio_valid_mask] @ audio_emb).astype(np.float32)
        # Boost matching BirdNET ONNX species hits smoothly into raw_cos_a
        if birdnet_preds:
            bn_map = {p["scientific_name"].lower(): float(p["prob"]) for p in birdnet_preds}
            for i, row in enumerate(species_rows):
                sci_l = str(row["scientific_name"]).lower()
                if sci_l in bn_map:
                    hit_score = 0.45 + 0.50 * bn_map[sci_l]
                    if audio_valid_mask[i]:
                        raw_cos_a[i] = max(float(raw_cos_a[i]), hit_score)
                    else:
                        raw_cos_a[i] = hit_score
                        audio_valid_mask[i] = True
        has_a_evidence = bool(np.any(audio_valid_mask))
        if has_a_evidence:
            for i in np.flatnonzero(audio_valid_mask):
                aff_a[i] = _sigmoid((float(raw_cos_a[i]) - mu_a) / max(sig_a, 1e-4))
    elif has_tab_ac and tabular_signals:
        # Tabular-only acoustic frequency band fit
        aff_a = np.array(
            [
                score_species_frequency_fit(
                    row,
                    tabular_signals.get("f_min_hz"),
                    tabular_signals.get("f_max_hz"),
                    tabular_signals.get("centroid_hz"),
                )
                for row in species_rows
            ],
            dtype=np.float32,
        )
        raw_cos_a = aff_a.copy()
        audio_valid_mask[:] = True
        has_a_evidence = True
        if alpha_a <= 0.0:
            alpha_a = 0.65

    raw_cos_v = np.zeros(n_sp, dtype=np.float32)
    aff_v = np.zeros(n_sp, dtype=np.float32)
    if has_v and vision_emb is not None and vision_protos is not None:
        raw_cos_v = (vision_protos @ vision_emb).astype(np.float32)
        aff_v = np.array([_sigmoid((float(c) - mu_v) / max(sig_v, 1e-4)) for c in raw_cos_v], dtype=np.float32)

    if has_a_evidence:
        masked_cos_a = np.where(audio_valid_mask, raw_cos_a, -1e9).astype(np.float32)
        p_a = _softmax(masked_cos_a, temp_a)
    else:
        p_a = np.zeros(n_sp, dtype=np.float32)
    p_v = _softmax(raw_cos_v, temp_v) if has_v else np.zeros(n_sp, dtype=np.float32)

    # Conflict check ("Evidence Tug-of-War")
    eff_a = float(alpha_a) if has_a_evidence else 0.0
    eff_v = float(alpha_v)
    jsd = 0.0
    conflict_flag = False
    conflict_type = "NONE"
    conflict_reason: str | None = None

    if (has_a or has_tab_ac) and has_v:
        if has_a_evidence:
            jsd = _js_divergence(p_a, p_v)
        top_a_idx = int(np.argmax(aff_a))
        top_v_idx = int(np.argmax(aff_v))
        if abs(alpha_a - alpha_v) > 0.30 and (jsd > 0.40 or min(alpha_a, alpha_v) < 0.25):
            conflict_flag = True
            conflict_type = "ASYMMETRIC_DEGRADATION"
            if alpha_a > alpha_v:
                if has_a_evidence:
                    eff_v *= 0.15
                    conflict_reason = (
                        f"Visual reliability degraded (alpha_v={alpha_v:.2f} << alpha_a={alpha_a:.2f}); "
                        f"resolved in favor of acoustic stream (top affinity '{species_rows[top_a_idx]['common_name']}')."
                    )
                else:
                    conflict_reason = (
                        f"Visual reliability degraded (alpha_v={alpha_v:.2f} << alpha_a={alpha_a:.2f}); "
                        f"no valid audio prototypes available for acoustic species scoring."
                    )
            else:
                eff_a *= 0.15
                conflict_reason = (
                    f"Acoustic reliability degraded (alpha_a={alpha_a:.2f} << alpha_v={alpha_v:.2f}); "
                    f"resolved in favor of visual stream (top affinity '{species_rows[top_v_idx]['common_name']}')."
                )
        elif has_a_evidence and eff_a > 0.60 and eff_v > 0.60 and top_a_idx != top_v_idx and jsd > 0.40:
            conflict_flag = True
            conflict_type = "CLEAN_CO_OCCURRENCE"
            conflict_reason = (
                f"Clean cross-modal divergence (JSD={jsd:.2f}): Audio detects "
                f"'{species_rows[top_a_idx]['common_name']}' ({aff_a[top_a_idx]:.2f}) while Camera sees "
                f"'{species_rows[top_v_idx]['common_name']}' ({aff_v[top_v_idx]:.2f}). Preserved as co-occurrence."
            )

    w_sum = max(eff_a + eff_v, 1e-9)
    sensory_aff = (eff_a * aff_a + eff_v * aff_v) / w_sum
    if modality_mode in ("AUDIO_ONLY", "IMAGE_ONLY", "TABULAR_ONLY"):
        max_s = float(np.max(sensory_aff))
        sensory_aff = sensory_aff * (0.92 + 0.08 * max_s)

    # Ecological plausibility for every species + Mac Aodha damped log-prior adjustment
    eco_map: dict[str, dict[str, Any]] = {}
    eco_scalar_map: dict[str, float] = {}
    logits_map: dict[str, float] = {}
    for i, row in enumerate(species_rows):
        tid = str(row["taxon_id"])
        eco_res = compute_ecological_plausibility(
            row,
            elevation_m=metadata.get("elevation_m"),
            habitat=metadata.get("habitat"),
            captured_hour=metadata.get("captured_hour"),
            imputed_fields=metadata.get("imputed_fields"),
        )
        eco_map[tid] = eco_res
        eco_scalar_map[tid] = float(eco_res["eco_plausibility"])
        # Convert affinity back to log-odds space cleanly for soft Bayesian adjustment
        aff_c = max(1e-4, min(1.0 - 1e-4, float(sensory_aff[i])))
        logits_map[tid] = math.log(aff_c / (1.0 - aff_c))

    adj_logits = apply_damped_bayesian_prior(logits_map, eco_scalar_map, lam=0.22, eps=0.05)
    adj_arr = np.array([adj_logits[str(r["taxon_id"])] for r in species_rows], dtype=np.float32)
    probs = _softmax(adj_arr, temp=1.0)
    # Free energy score (higher = more ID-like)
    free_energy = float(math.log(float(np.sum(np.exp(np.clip(adj_arr, -20.0, 20.0)))) + 1e-12))

    # Rank candidates using sensory affinity (so ecology never hides an unexpected range anomaly)
    order = np.argsort(-sensory_aff)
    top_idx = int(order[0])
    second_idx = int(order[1]) if n_sp > 1 else top_idx
    s_max = float(sensory_aff[top_idx])
    s_second = float(sensory_aff[second_idx]) if n_sp > 1 else 0.0
    margin = float(s_max - s_second) if n_sp > 1 else float(s_max)

    # Support explicit tabular s_max override when tabular QA/telemetry includes precomputed scores
    if tabular_signals and tabular_signals.get("s_max_override") is not None and not has_a and not has_v:
        s_max = float(np.clip(tabular_signals["s_max_override"], 0.0, 1.0))
        margin = max(margin, 0.25)

    top_candidates = []
    for idx in order[:5]:
        r = species_rows[int(idx)]
        tid = str(r["taxon_id"])
        i_idx = int(idx)
        top_candidates.append(
            {
                "taxon_id": tid,
                "scientific_name": r["scientific_name"],
                "common_name": r["common_name"],
                "family": r["taxonomic_family"],
                "sensory_affinity": round(float(sensory_aff[i_idx]), 4),
                "audio_affinity": round(float(aff_a[i_idx]), 4) if audio_valid_mask[i_idx] else None,
                "vision_affinity": round(float(aff_v[i_idx]), 4) if has_v else None,
                "audio_cos": round(float(raw_cos_a[i_idx]), 4) if (has_a and audio_valid_mask[i_idx]) else None,
                "vision_cos": round(float(raw_cos_v[i_idx]), 4) if has_v else None,
                "eco_plausibility": eco_scalar_map[tid],
                "conformal_p_score": round(float(1.0 - probs[i_idx]), 4),
            }
        )

    best_tid = str(species_rows[top_idx]["taxon_id"])
    return {
        "modality_mode": modality_mode,
        "alpha_a": round(float(alpha_a), 4),
        "alpha_v": round(float(alpha_v), 4),
        "eff_alpha_a": round(eff_a, 4),
        "eff_alpha_v": round(eff_v, 4),
        "s_max": round(s_max, 4),
        "s_second": round(s_second, 4),
        "margin": round(margin, 4),
        "free_energy": round(free_energy, 4),
        "modal_divergence": round(jsd, 4),
        "conflict_flag": conflict_flag,
        "conflict_type": conflict_type,
        "conflict_reason": conflict_reason,
        "top_species_row": species_rows[top_idx],
        "top_candidates": top_candidates,
        "sensory_affinities": sensory_aff,
        "probs": probs,
        "eco_best": eco_map[best_tid],
        "audio_sim_top1": round(float(raw_cos_a[top_idx]), 4) if (has_a and audio_valid_mask[top_idx]) else None,
        "vision_sim_top1": round(float(raw_cos_v[top_idx]), 4) if has_v else None,
    }

