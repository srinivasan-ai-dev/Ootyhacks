"""Calibrated 4-Way Open-Set Gate, Split Conformal Prediction, RMD OOD & Taxonomic Backoff."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf

from canopy.config import CONFIG


class OpenSetCalibrator:
    """Computes LedoitWolf Relative Mahalanobis + 1-NN cosine OOD & Split Conformal sets."""

    def __init__(self) -> None:
        self.mean_vec: np.ndarray | None = None
        self.prec_matrix: np.ndarray | None = None
        self.known_protos: np.ndarray | None = None
        self.d_95: float = CONFIG.d_95_ood
        self.q_hat: float = CONFIG.conformal_qhat

    def fit(self, embeddings: np.ndarray, val_ood_scores: np.ndarray | None = None, val_nonconf: np.ndarray | None = None) -> None:
        if embeddings.ndim != 2 or embeddings.shape[0] < 4:
            return
        self.known_protos = embeddings.astype(np.float32)
        self.mean_vec = np.mean(embeddings, axis=0, keepdims=True).astype(np.float32)
        try:
            lw = LedoitWolf().fit(embeddings)
            self.prec_matrix = lw.precision_.astype(np.float32)
        except Exception:
            self.prec_matrix = None
        if val_ood_scores is not None and val_ood_scores.size >= 5:
            self.d_95 = float(np.quantile(val_ood_scores, 0.95))
        if val_nonconf is not None and val_nonconf.size >= 5:
            n = val_nonconf.size
            level = min(1.0, ((n + 1) * (1.0 - CONFIG.conformal_alpha)) / n)
            self.q_hat = float(np.quantile(val_nonconf, level))

    def score_ood(self, vec: np.ndarray | None, s_max: float) -> float:
        """Compute normalized OOD distance combining regularized Mahalanobis and affinity gap."""
        cos_gap = max(0.0, 1.0 - float(s_max)) * 4.5
        if vec is None or self.mean_vec is None or self.prec_matrix is None:
            return round(cos_gap, 4)
        if vec.shape[0] != self.mean_vec.shape[1]:
            return round(cos_gap, 4)
        diff = (vec.reshape(1, -1) - self.mean_vec).astype(np.float32)
        m_dist = float(np.sqrt(max(0.0, float((diff @ self.prec_matrix @ diff.T)[0, 0]))))
        # Relative scaling against embedding dimension so threshold d_95 stays well-conditioned
        m_norm = m_dist / max(1.0, float(np.sqrt(vec.shape[0]) * 0.5))
        return round(0.55 * m_norm + 0.45 * cos_gap, 4)


def run_taxonomic_backoff(
    vision_emb: np.ndarray | None,
    audio_emb: np.ndarray | None,
    anchors: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """
    Climb Tree-of-Life anchors (Genus -> Family -> Order -> Class + Acoustic Guilds)
    and return the deepest rank clearing calibrated threshold, or explicit cutoff none-match.
    """
    if not anchors or (vision_emb is None and audio_emb is None):
        return [], None

    rank_order = ["GENUS", "FAMILY", "ORDER", "CLASS", "ACOUSTIC_GUILD"]
    rank_thresh = {
        "GENUS": CONFIG.tau_genus_backoff,
        "FAMILY": CONFIG.tau_family_backoff,
        "ORDER": CONFIG.tau_order_backoff,
        "CLASS": CONFIG.tau_order_backoff,
        "ACOUSTIC_GUILD": 0.35,
    }

    best_by_rank: dict[str, dict[str, Any]] = {}
    for anc in anchors:
        rank = str(anc["rank_level"]).upper()
        mod = str(anc["modality"]).upper()
        vec = anc["vec"]
        if mod == "VISION" and vision_emb is not None and vec.shape[0] == vision_emb.shape[0]:
            sim = float(np.dot(vec, vision_emb))
        elif mod == "AUDIO" and audio_emb is not None and vec.shape[0] == audio_emb.shape[0]:
            sim = float(np.dot(vec, audio_emb))
        else:
            continue
        cur = best_by_rank.get(rank)
        if cur is None or sim > cur["score"]:
            best_by_rank[rank] = {
                "rank": rank,
                "label": anc["taxon_label"],
                "score": round(sim, 4),
                "threshold": rank_thresh.get(rank, 0.25),
                "passed": sim >= rank_thresh.get(rank, 0.25),
            }

    chain = [best_by_rank[r] for r in rank_order if r in best_by_rank]
    # Deepest rank that cleared its threshold
    deepest = next((node for node in chain if node["passed"]), None)
    return chain, deepest


def evaluate_4way_gate(
    fusion: dict[str, Any],
    bio_purity: float,
    audio_diag: dict[str, Any],
    vision_diag: dict[str, Any],
    neglabel_bio_vs_artefact: tuple[float, float] | None,
    vision_emb: np.ndarray | None,
    audio_emb: np.ndarray | None,
    taxonomic_anchors: list[dict[str, Any]],
    calibrator: OpenSetCalibrator,
    tabular_signals: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Execute strict calibrated 4-Way Open-Set Decision Gate:
      1. NOISE_ARTEFACT (with optional ANTHROPOGENIC_THREAT)
      2. UNFAMILIAR_BIOLOGICAL (with Hierarchical Taxonomic Backoff or Cutoff)
      3. AMBIGUOUS (low reliability, clean conflict, margin squeeze, or |C(x)| >= 2)
      4. KNOWN_SPECIES (with optional KNOWN_WITH_ECOLOGICAL_ANOMALY)
    """
    alpha_a = float(fusion["alpha_a"])
    alpha_v = float(fusion["alpha_v"])
    s_max = float(fusion["s_max"])
    margin = float(fusion["margin"])
    probs = fusion["probs"]
    eco_best = fusion["eco_best"]
    top_candidates = fusion["top_candidates"]

    if tabular_signals and tabular_signals.get("ood_override") is not None:
        ood_distance = float(tabular_signals["ood_override"])
    else:
        ood_distance = calibrator.score_ood(vision_emb if vision_emb is not None else audio_emb, s_max)

    d_95 = float(calibrator.d_95)
    q_hat = float(calibrator.q_hat)
    conformal_set = [c for c in top_candidates if float(c["conformal_p_score"]) <= q_hat]
    conformal_size = len(conformal_set)

    # Check threat flags (chainsaw/gunshot/vehicle/person)
    yamnet_threat = float(audio_diag.get("yamnet_threat_prob") or 0.0)
    vision_threat = bool(vision_diag.get("threat_roi_detected", False))
    is_threat = yamnet_threat >= 0.35 or vision_threat

    # Check NegLabel foliage/noise dominance on vision
    neg_artefact_dominant = False
    if neglabel_bio_vs_artefact is not None:
        bio_txt, neg_txt = neglabel_bio_vs_artefact
        neg_artefact_dominant = neg_txt > (bio_txt + 0.025)

    # 1. NOISE / ARTEFACT GATE
    audio_is_noise = audio_diag.get("present") and (
        float(audio_diag.get("snr_active_db", -40.0)) < CONFIG.snr_floor_db
        or (
            float(audio_diag.get("ndsi", 0.0)) < CONFIG.ndsi_noise_floor
            and float(audio_diag.get("aci_norm", 0.0)) < CONFIG.aci_noise_floor
        )
        or (
            float(audio_diag.get("spectral_entropy", 0.0)) > 0.92
            and float(audio_diag.get("tonality", 1.0)) < 0.50
        )
        or (
            float(audio_diag.get("yamnet_noise_prob", 0.0))
            > float(audio_diag.get("yamnet_bio_prob", 0.0)) + 0.22
            and (
                float(audio_diag.get("ndsi", 0.0)) < 0.20
                or float(audio_diag.get("aci_norm", 0.0)) < 0.20
                or float(audio_diag.get("snr_active_db", 0.0)) < 8.0
            )
        )
    )
    vision_is_blank = vision_diag.get("present") and (
        int(vision_diag.get("roi_count", 0)) == 0 and float(vision_diag.get("fg_saliency", 0.0)) < 0.22
    )

    rationale: list[str] = []
    backoff_chain: list[dict[str, Any]] = []
    deepest_backoff: dict[str, Any] | None = None
    predicted_taxon: str | None = None
    predicted_common: str | None = None
    predicted_taxon_id: str | None = None
    gate_substatus = "NONE"

    # Both active modalities are non-biological OR anthropogenic threat dominates
    active_audio = bool(audio_diag.get("present"))
    active_vision = bool(vision_diag.get("present"))
    strong_animal_roi = int(vision_diag.get("roi_count", 0)) > 0 and float(vision_diag.get("fg_saliency", 0.0)) >= 0.55
    neg_vision_reject = neg_artefact_dominant and not strong_animal_roi
    no_bio_anywhere = (
        bio_purity < 0.32
        or (active_audio and not active_vision and audio_is_noise)
        or (active_vision and not active_audio and (vision_is_blank or neg_vision_reject))
        or (active_audio and active_vision and audio_is_noise and (vision_is_blank or neg_vision_reject))
    )

    if is_threat and no_bio_anywhere:
        gate_status = "NOISE_ARTEFACT"
        gate_substatus = "ANTHROPOGENIC_THREAT"
        confidence = round(max(0.70, min(0.99, max(yamnet_threat, 0.80 if vision_threat else 0.70))), 4)
        rationale.append(
            f"Detected anthropogenic disturbance signal (yamnet_threat={yamnet_threat:.2f}, "
            f"vision_human_vehicle={vision_threat}); excluded from wildlife classes."
        )
    elif no_bio_anywhere:
        gate_status = "NOISE_ARTEFACT"
        confidence = round(max(0.65, min(0.99, 1.0 - bio_purity)), 4)
        rationale.append(
            f"Environmental noise/blank frame rejected (bio_purity={bio_purity:.2f}, "
            f"audio_noise={audio_is_noise}, vision_blank={vision_is_blank})."
        )
    # 2. CLEAN CO-OCCURRENCE CONFLICT -> AMBIGUOUS (preserve both taxa instead of averaging)
    elif fusion["conflict_type"] == "CLEAN_CO_OCCURRENCE":
        gate_status = "AMBIGUOUS"
        gate_substatus = "CLEAN_CO_OCCURRENCE"
        backoff_chain, deepest_backoff = run_taxonomic_backoff(vision_emb, audio_emb, taxonomic_anchors)
        confidence = round(float(max(0.35, min(0.72, max(alpha_a, alpha_v) * 0.70))), 4)
        rationale.append(fusion.get("conflict_reason") or "Clean cross-modal co-occurrence preserved.")
    # 3. UNFAMILIAR BIOLOGICAL OBSERVATION (Strong biological signal + OOD / empty conformal set)
    elif bio_purity >= CONFIG.bio_purity_floor and (
        s_max < CONFIG.tau_novel or ood_distance > d_95 or conformal_size == 0
    ):
        gate_status = "UNFAMILIAR_BIOLOGICAL"
        if fusion.get("conflict_type") == "ASYMMETRIC_DEGRADATION":
            gate_substatus = "ASYMMETRIC_DEGRADATION"
        backoff_chain, deepest_backoff = run_taxonomic_backoff(vision_emb, audio_emb, taxonomic_anchors)
        if deepest_backoff is None:
            backoff_label = "No close taxonomic relative above threshold"
            backoff_rank = "NONE"
            backoff_score = 0.0
        else:
            backoff_label = deepest_backoff["label"]
            backoff_rank = deepest_backoff["rank"]
            backoff_score = deepest_backoff["score"]
        confidence = round(min(0.98, max(0.55, 0.50 * bio_purity + 0.50 * min(1.0, ood_distance / max(d_95, 1e-4)))), 4)
        rationale.append(
            f"Strong biological signal (bio_purity={bio_purity:.2f}) falls outside known species envelope "
            f"(S_max={s_max:.2f} vs tau_novel={CONFIG.tau_novel:.2f}, OOD={ood_distance:.2f} vs d95={d_95:.2f}, "
            f"conformal_set_size={conformal_size})."
        )
        rationale.append(f"Taxonomic backoff result: {backoff_rank} -> {backoff_label} (score={backoff_score:.2f}).")
    # 3. AMBIGUOUS / LOW-CONFIDENCE OBSERVATION
    elif (
        max(alpha_a, alpha_v) < 0.35
        or bio_purity < CONFIG.bio_purity_floor
        or (CONFIG.tau_novel <= s_max < CONFIG.tau_known)
        or margin < CONFIG.delta_margin
        or conformal_size >= 2
    ):
        gate_status = "AMBIGUOUS"
        if fusion["conflict_type"] == "ASYMMETRIC_DEGRADATION":
            gate_substatus = "ASYMMETRIC_DEGRADATION"
        backoff_chain, deepest_backoff = run_taxonomic_backoff(vision_emb, audio_emb, taxonomic_anchors)
        confidence = round(float(max(0.20, min(0.72, s_max * max(alpha_a, alpha_v)))), 4)
        rationale.append(
            f"Routed to AMBIGUOUS: max_reliability={max(alpha_a, alpha_v):.2f}, bio_purity={bio_purity:.2f}, "
            f"S_max={s_max:.2f}, margin={margin:.2f}, conformal_set_size={conformal_size}."
        )
        if fusion.get("conflict_reason"):
            rationale.append(fusion["conflict_reason"])
    # 4. KNOWN SPECIES (Verified Singleton inside OOD Envelope)
    else:
        gate_status = "KNOWN_SPECIES"
        top_row = fusion["top_species_row"]
        predicted_taxon = str(top_row["scientific_name"])
        predicted_common = str(top_row["common_name"])
        predicted_taxon_id = str(top_row["taxon_id"])
        confidence = round(float(min(0.99, max(0.60, s_max * max(alpha_a, alpha_v) ** 0.25))), 4)

        if fusion["conflict_type"] == "ASYMMETRIC_DEGRADATION":
            gate_substatus = "ASYMMETRIC_DEGRADATION"
        if not eco_best.get("metadata_skipped") and float(eco_best["eco_plausibility"]) < CONFIG.tau_eco:
            gate_substatus = "KNOWN_WITH_ECOLOGICAL_ANOMALY"
            rationale.append(
                f"Perceptual match '{predicted_common}' ({s_max:.2f}) conflicts with ecological bounds "
                f"(P_e={eco_best['eco_plausibility']:.2f} < tau_eco={CONFIG.tau_eco:.2f}) — range/diel anomaly."
            )
        else:
            rationale.append(
                f"Verified known species '{predicted_common}' ({predicted_taxon}): "
                f"S_max={s_max:.2f} >= {CONFIG.tau_known:.2f}, margin={margin:.2f}, OOD={ood_distance:.2f} <= {d_95:.2f}."
            )

    if is_threat and gate_status != "KNOWN_SPECIES" and gate_substatus != "ANTHROPOGENIC_THREAT":
        gate_substatus = "ANTHROPOGENIC_THREAT"
        rationale.append(
            f"Anthropogenic threat alert triggered (yamnet_threat={yamnet_threat:.2f}, "
            f"vision_human_vehicle={vision_threat})."
        )

    return {
        "gate_status": gate_status,
        "gate_substatus": gate_substatus,
        "predicted_taxon": predicted_taxon,
        "predicted_common_name": predicted_common,
        "predicted_taxon_id": predicted_taxon_id,
        "taxonomic_backoff_rank": deepest_backoff["rank"] if deepest_backoff else ("NONE" if gate_status == "UNFAMILIAR_BIOLOGICAL" else None),
        "taxonomic_backoff_label": (
            deepest_backoff["label"]
            if deepest_backoff
            else ("No close taxonomic relative above threshold" if gate_status == "UNFAMILIAR_BIOLOGICAL" else None)
        ),
        "taxonomic_backoff_score": deepest_backoff["score"] if deepest_backoff else 0.0,
        "taxonomic_backoff_chain": backoff_chain,
        "confidence": confidence,
        "ood_distance": round(ood_distance, 4),
        "ood_threshold_d95": round(d_95, 4),
        "conformal_set_size": conformal_size,
        "conformal_qhat": round(q_hat, 4),
        "decision_rationale": rationale,
    }

