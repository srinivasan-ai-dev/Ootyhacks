"""Tests for Sections 4C, 4E, 4F: Multimodal fusion, conflicts, 4-Way Gate, Backoff & Plausibility."""

from __future__ import annotations

import numpy as np

from canopy.fusion.ecology import compute_ecological_plausibility
from canopy.fusion.multimodal import compute_audio_reliability, compute_vision_reliability, fuse_modalities
from canopy.fusion.openset import OpenSetCalibrator, evaluate_4way_gate


def _sample_species() -> list[dict]:
    return [
        {
            "taxon_id": "SP_A",
            "scientific_name": "Nilgiritragus hylocrius",
            "common_name": "Nilgiri Tahr",
            "taxonomic_order": "Artiodactyla",
            "taxonomic_family": "Bovidae",
            "taxonomic_genus": "Nilgiritragus",
            "elevation_min_m": 1200.0,
            "elevation_max_m": 2650.0,
            "habitats_json": '["Shola Grassland"]',
            "diel_pattern": "DIURNAL",
            "conservation_status": "EN",
        },
        {
            "taxon_id": "SP_B",
            "scientific_name": "Pavo cristatus",
            "common_name": "Indian Peafowl",
            "taxonomic_order": "Galliformes",
            "taxonomic_family": "Phasianidae",
            "taxonomic_genus": "Pavo",
            "elevation_min_m": 0.0,
            "elevation_max_m": 1100.0,
            "habitats_json": '["Dry Deciduous Forest"]',
            "diel_pattern": "DIURNAL",
            "conservation_status": "LC",
        },
    ]


def test_ecological_plausibility_and_missing_metadata_guard() -> None:
    sp = _sample_species()[0]
    ok = compute_ecological_plausibility(sp, elevation_m=2100.0, habitat="Shola Grassland", captured_hour=10)
    assert ok["metadata_skipped"] is False
    assert ok["eco_plausibility"] >= 0.90

    bad = compute_ecological_plausibility(sp, elevation_m=200.0, habitat="Dry Scrub", captured_hour=2)
    assert bad["eco_plausibility"] < 0.30

    skipped = compute_ecological_plausibility(
        sp,
        elevation_m=1800.0,
        habitat="Shola Montane Forest",
        captured_hour=12,
        imputed_fields={"elevation_m": "nilgiri_median_fallback", "habitat": "nilgiri_default_habitat", "captured_at": "fallback_noon"},
    )
    assert skipped["metadata_skipped"] is True
    assert skipped["eco_plausibility"] == 0.75


def test_4way_gate_and_missing_modality_and_conflicts() -> None:
    species = _sample_species()
    rng = np.random.default_rng(9)
    v_a = rng.normal(size=512).astype(np.float32)
    v_a /= np.linalg.norm(v_a)
    v_b = -v_a.copy()
    v_protos = np.stack([v_a, v_b], axis=0)
    a_a = rng.normal(size=1024).astype(np.float32)
    a_a /= np.linalg.norm(a_a)
    a_b = -a_a.copy()
    a_protos = np.stack([a_a, a_b], axis=0)

    anchors = [
        {"rank_level": "ORDER", "taxon_label": "Anura (Frogs)", "modality": "VISION", "vec": np.ones(512, dtype=np.float32) / np.sqrt(512)},
    ]
    cal = OpenSetCalibrator()
    cal.d_95 = 2.45

    # 1. Clean Known Species (Image-only missing audio cleanly supported)
    alpha_v = compute_vision_reliability(True, sharpness_score=0.90, haze_fog_index=0.05, roi_conf=0.90, exposure_score=0.90)
    fusion_known = fuse_modalities(
        species, audio_emb=None, vision_emb=v_a, audio_protos=a_protos, vision_protos=v_protos,
        alpha_a=0.0, alpha_v=alpha_v, metadata={"elevation_m": 2100.0, "habitat": "Shola Grassland", "captured_hour": 10},
        calibration={"mu_vision": 0.40, "sigma_vision": 0.12},
    )
    assert fusion_known["modality_mode"] == "IMAGE_ONLY"
    gate_k = evaluate_4way_gate(
        fusion_known, bio_purity=0.92,
        audio_diag={"present": False}, vision_diag={"present": True, "roi_count": 1, "fg_saliency": 0.8},
        neglabel_bio_vs_artefact=(0.40, 0.15), vision_emb=v_a, audio_emb=None,
        taxonomic_anchors=anchors, calibrator=cal,
    )
    assert gate_k["gate_status"] == "KNOWN_SPECIES"
    assert gate_k["predicted_taxon"] == "Nilgiritragus hylocrius"

    # 2. Environmental Noise + Threat subtag
    gate_noise = evaluate_4way_gate(
        fusion_known, bio_purity=0.10,
        audio_diag={"present": True, "snr_active_db": -5.0, "ndsi": -0.7, "aci_norm": 0.05, "yamnet_noise_prob": 0.90, "yamnet_bio_prob": 0.05, "yamnet_threat_prob": 0.85},
        vision_diag={"present": False}, neglabel_bio_vs_artefact=None,
        vision_emb=None, audio_emb=None, taxonomic_anchors=anchors, calibrator=cal,
    )
    assert gate_noise["gate_status"] == "NOISE_ARTEFACT"
    assert gate_noise["gate_substatus"] == "ANTHROPOGENIC_THREAT"

    # 3. Unfamiliar Biological Observation -> Taxonomic Backoff
    v_ortho = np.ones(512, dtype=np.float32)
    v_ortho = v_ortho - np.dot(v_ortho, v_a) * v_a
    v_ortho /= np.linalg.norm(v_ortho)
    fusion_unk = fuse_modalities(
        species, audio_emb=None, vision_emb=v_ortho, audio_protos=a_protos, vision_protos=v_protos,
        alpha_a=0.0, alpha_v=0.88, metadata={"elevation_m": 2100.0, "habitat": "Shola Grassland", "captured_hour": 22},
        calibration={"mu_vision": 0.40, "sigma_vision": 0.12},
    )
    gate_u = evaluate_4way_gate(
        fusion_unk, bio_purity=0.88,
        audio_diag={"present": False}, vision_diag={"present": True, "roi_count": 1, "fg_saliency": 0.8},
        neglabel_bio_vs_artefact=(0.40, 0.15), vision_emb=v_ortho, audio_emb=None,
        taxonomic_anchors=anchors, calibrator=cal,
    )
    assert gate_u["gate_status"] == "UNFAMILIAR_BIOLOGICAL"
    assert gate_u["predicted_taxon"] is None
    assert gate_u["taxonomic_backoff_rank"] == "ORDER"

    # 4. Clean Cross-Modal Co-occurrence Conflict -> Routed to AMBIGUOUS with CLEAN_CO_OCCURRENCE
    fusion_conf = fuse_modalities(
        species, audio_emb=a_b, vision_emb=v_a, audio_protos=a_protos, vision_protos=v_protos,
        alpha_a=0.88, alpha_v=0.88, metadata={"elevation_m": 1000.0, "habitat": "Shola Grassland", "captured_hour": 10},
        calibration={"mu_vision": 0.40, "sigma_vision": 0.12, "mu_audio": 0.40, "sigma_audio": 0.12},
    )
    assert fusion_conf["conflict_flag"] is True
    assert fusion_conf["conflict_type"] == "CLEAN_CO_OCCURRENCE"
    gate_c = evaluate_4way_gate(
        fusion_conf, bio_purity=0.85,
        audio_diag={"present": True, "snr_active_db": 18.0, "ndsi": 0.5, "aci_norm": 0.6, "yamnet_bio_prob": 0.85, "yamnet_noise_prob": 0.05},
        vision_diag={"present": True, "roi_count": 1, "fg_saliency": 0.8},
        neglabel_bio_vs_artefact=(0.40, 0.15), vision_emb=v_a, audio_emb=a_b,
        taxonomic_anchors=anchors, calibrator=cal,
    )
    assert gate_c["gate_status"] == "AMBIGUOUS"
    assert gate_c["gate_substatus"] == "CLEAN_CO_OCCURRENCE"

