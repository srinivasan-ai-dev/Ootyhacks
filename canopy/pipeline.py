"""End-to-end CANOPY-OS inference orchestrator joining audio, vision, fusion, and SQLite."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from canopy.adaption_pipe.dossier import build_offline_dossier
from canopy.audio.dsp import compute_audio_dsp, load_audio_safe
from canopy.audio.embedder import ACOUSTIC_EMBEDDER
from canopy.audio.event_segmenter import segment_overlapping_events
from canopy.config import CONFIG
from canopy.db import get_connection, pack_vector, transaction, unpack_vector
from canopy.discovery.clusterer import cluster_unfamiliar_observations
from canopy.discovery.priority import compute_priority_score
from canopy.discovery.ssl_adapter import SSLDomainAdapter
from canopy.fusion.multimodal import (
    SIGMA_VISION,
    VISION_ROI_SIGMOID_CENTER,
    compute_audio_reliability,
    compute_vision_reliability,
    fuse_modalities,
)
from canopy.fusion.openset import OpenSetCalibrator, evaluate_4way_gate
from canopy.fusion.tabular_encoder import extract_tabular_signals
from canopy.vision.detector import ROI_DETECTOR
from canopy.vision.embedder import VISION_EMBEDDER
from canopy.vision.quality import compute_visual_quality, load_image_rgb

_CALIBRATOR_CACHE: dict[str, Any] = {"calibrator": OpenSetCalibrator(), "loaded_count": -1}


def load_reference_bank(db_path: Path | None = None) -> tuple[list[dict[str, Any]], np.ndarray | None, np.ndarray | None, list[dict[str, Any]]]:
    """Load non-held-out species prototypes and taxonomic backoff anchors from SQLite."""
    conn = get_connection(db_path)
    sp_rows = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM species_reference WHERE is_held_out = 0 ORDER BY taxon_id"
        ).fetchall()
    ]
    anchor_rows = [dict(r) for r in conn.execute("SELECT * FROM taxonomic_anchors").fetchall()]

    # Lazily populate missing text prototypes for BioCLIP if species were inserted without vision blobs
    missing_vis = [r for r in sp_rows if r.get("vision_proto_vec") is None]
    if missing_vis:
        vecs = [
            VISION_EMBEDDER.encode_species_prototype(
                r["taxonomic_order"],
                r["taxonomic_family"],
                r["taxonomic_genus"],
                r["scientific_name"],
                r["common_name"],
            )
            for r in missing_vis
        ]
        with transaction(db_path) as wconn:
            for r, v in zip(missing_vis, vecs):
                blob = pack_vector(v)
                r["vision_proto_vec"] = blob
                wconn.execute("UPDATE species_reference SET vision_proto_vec = ? WHERE taxon_id = ?", (blob, r["taxon_id"]))

    audio_vecs: list[np.ndarray] = []
    vision_vecs: list[np.ndarray] = []
    for r in sp_rows:
        av = unpack_vector(r.get("audio_proto_vec"))
        vv = unpack_vector(r.get("vision_proto_vec"))
        audio_vecs.append(av if av is not None and av.shape[0] == 1024 else np.zeros(1024, dtype=np.float32))
        vision_vecs.append(vv if vv is not None and vv.shape[0] == 512 else np.zeros(512, dtype=np.float32))

    audio_mat = np.stack(audio_vecs, axis=0) if sp_rows else None
    vision_mat = np.stack(vision_vecs, axis=0) if sp_rows else None

    parsed_anchors: list[dict[str, Any]] = []
    for a in anchor_rows:
        avec = unpack_vector(a.get("anchor_vec"))
        if avec is not None:
            parsed_anchors.append({**a, "vec": avec})

    # Fit LedoitWolf OOD calibrator on vision prototypes if changed
    if vision_mat is not None and len(sp_rows) >= 4 and _CALIBRATOR_CACHE["loaded_count"] != len(sp_rows):
        cal = OpenSetCalibrator()
        cal.fit(vision_mat)
        _CALIBRATOR_CACHE["calibrator"] = cal
        _CALIBRATOR_CACHE["loaded_count"] = len(sp_rows)

    return sp_rows, audio_mat, vision_mat, parsed_anchors


def ensure_default_taxonomic_anchors(db_path: Path | None = None) -> None:
    """Seed Order/Family/Class TreeOfLife BioCLIP anchors + acoustic guild anchors idempotently."""
    conn = get_connection(db_path)
    existing_vis = conn.execute("SELECT COUNT(*) FROM taxonomic_anchors WHERE modality = 'VISION'").fetchone()[0]
    existing_aud = conn.execute("SELECT COUNT(*) FROM taxonomic_anchors WHERE modality = 'AUDIO'").fetchone()[0]
    if existing_vis >= 10 and existing_aud >= 3:
        return

    vision_anchors = [
        ("ANC_ORD_ARTIODACTYLA", "ORDER", "Artiodactyla (Ungulates / Deer / Gaur / Tahr)", "VISION", "Animalia Chordata Mammalia Artiodactyla"),
        ("ANC_ORD_PRIMATES", "ORDER", "Primates (Macaques / Langurs)", "VISION", "Animalia Chordata Mammalia Primates"),
        ("ANC_ORD_CARNIVORA", "ORDER", "Carnivora (Martens / Civets / Wild Cats)", "VISION", "Animalia Chordata Mammalia Carnivora"),
        ("ANC_ORD_RODENTIA", "ORDER", "Rodentia (Giant Squirrels / Flying Squirrels)", "VISION", "Animalia Chordata Mammalia Rodentia"),
        ("ANC_ORD_PASSERIFORMES", "ORDER", "Passeriformes (Songbirds / Laughingthrushes / Flycatchers)", "VISION", "Animalia Chordata Aves Passeriformes"),
        ("ANC_ORD_GALLIFORMES", "ORDER", "Galliformes (Peafowl / Junglefowl)", "VISION", "Animalia Chordata Aves Galliformes"),
        ("ANC_ORD_ANURA", "ORDER", "Anura (Frogs & Toads)", "VISION", "Animalia Chordata Amphibia Anura"),
        ("ANC_FAM_RHACOPHORIDAE", "FAMILY", "Rhacophoridae (Bush Frogs)", "VISION", "Animalia Chordata Amphibia Anura Rhacophoridae"),
        ("ANC_FAM_NYCTIBATRACHIDAE", "FAMILY", "Nyctibatrachidae (Night Frogs)", "VISION", "Animalia Chordata Amphibia Anura Nyctibatrachidae"),
        ("ANC_FAM_LEIOTHRICHIDAE", "FAMILY", "Leiothrichidae (Laughingthrushes)", "VISION", "Animalia Chordata Aves Passeriformes Leiothrichidae"),
        ("ANC_FAM_MUSCICAPIDAE", "FAMILY", "Muscicapidae (Old World Flycatchers)", "VISION", "Animalia Chordata Aves Passeriformes Muscicapidae"),
        ("ANC_FAM_BOVIDAE", "FAMILY", "Bovidae (Caprids & Wild Bovids)", "VISION", "Animalia Chordata Mammalia Artiodactyla Bovidae"),
        ("ANC_FAM_MUSTELIDAE", "FAMILY", "Mustelidae (Martens & Otters)", "VISION", "Animalia Chordata Mammalia Carnivora Mustelidae"),
    ]
    prompts = [row[4] for row in vision_anchors]
    vecs = VISION_EMBEDDER.encode_texts(prompts)

    # Canonical bioacoustic guild reference waveforms for AUDIO_ONLY taxonomic backoff
    sr_a = 16000
    t_a = np.linspace(0.0, 3.0, sr_a * 3, endpoint=False, dtype=np.float32)
    w_anura = ((np.sin(2 * np.pi * 3.5 * t_a) > 0.3).astype(np.float32)) * (
        0.55 * np.sin(2 * np.pi * 2600.0 * t_a) + 0.25 * np.sin(2 * np.pi * 5200.0 * t_a)
    )
    w_songbird = ((t_a > 0.3) & (t_a < 2.7)).astype(np.float32) * np.sin(
        2 * np.pi * (3800.0 * t_a + 320.0 * np.sin(2 * np.pi * 4.5 * t_a) / (2 * np.pi * 4.5))
    )
    w_mammal = ((np.sin(2 * np.pi * 2.0 * t_a) > 0.0).astype(np.float32)) * (
        0.6 * np.sin(2 * np.pi * 420.0 * t_a) + 0.3 * np.sin(2 * np.pi * 840.0 * t_a)
    )
    audio_anchors = [
        ("ANC_AUD_ANURA", "ACOUSTIC_GUILD", "Anura Nocturnal Amphibian Guild (1.5-5.5 kHz Trill)", "AUDIO", ACOUSTIC_EMBEDDER.embed_waveform(w_anura, sr_a).embedding_1024),
        ("ANC_AUD_PASSERIFORMES", "ACOUSTIC_GUILD", "Passeriformes Montane Avian Guild (2.2-7.5 kHz FM)", "AUDIO", ACOUSTIC_EMBEDDER.embed_waveform(w_songbird, sr_a).embedding_1024),
        ("ANC_AUD_MAMMALIA", "ACOUSTIC_GUILD", "Mammalia Low-Band Vocal Guild (150-1200 Hz)", "AUDIO", ACOUSTIC_EMBEDDER.embed_waveform(w_mammal, sr_a).embedding_1024),
    ]

    with transaction(db_path) as wconn:
        for (aid, rank, label, mod, _), vec in zip(vision_anchors, vecs):
            wconn.execute(
                """
                INSERT OR IGNORE INTO taxonomic_anchors (anchor_id, rank_level, taxon_label, modality, anchor_vec, calibration_threshold)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (aid, rank, label, mod, pack_vector(vec), 0.23 if rank == "ORDER" else 0.26),
            )
        for aid, rank, label, mod, vec in audio_anchors:
            wconn.execute(
                """
                INSERT OR IGNORE INTO taxonomic_anchors (anchor_id, rank_level, taxon_label, modality, anchor_vec, calibration_threshold)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (aid, rank, label, mod, pack_vector(vec), 0.42),
            )


def analyze_observation(
    obs_record: dict[str, Any],
    *,
    persist: bool = True,
    db_path: Path | None = None,
    generate_visuals: bool = True,
    priority_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run complete multimodal CANOPY-OS analysis on one observation record."""
    ensure_default_taxonomic_anchors(db_path)
    species_rows, audio_protos, vision_protos, anchors = load_reference_bank(db_path)
    calibrator: OpenSetCalibrator = _CALIBRATOR_CACHE["calibrator"]

    obs_id = str(obs_record.get("obs_id") or f"OBS-{uuid.uuid4().hex[:10].upper()}")
    site_id = str(obs_record.get("site_id") or "NILGIRI_S01")
    captured_at = str(obs_record.get("captured_at") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    captured_hour = int(obs_record.get("captured_hour") if obs_record.get("captured_hour") is not None else 12)
    elevation_m = float(obs_record.get("elevation_m") if obs_record.get("elevation_m") is not None else 1800.0)
    habitat = str(obs_record.get("habitat") or "Shola Montane Forest")
    imputed_fields = obs_record.get("imputed_fields") or {}
    if isinstance(imputed_fields, str):
        imputed_fields = json.loads(imputed_fields)

    audio_path = obs_record.get("audio_path")
    image_path = obs_record.get("image_path")
    tab_raw = obs_record.get("tabular_features") or obs_record.get("tabular_features_json")
    if isinstance(tab_raw, str):
        tab_raw = json.loads(tab_raw)
    tab_signals = extract_tabular_signals(tab_raw)

    # --- 1. AUDIO PROCESSING ---
    audio_diag: dict[str, Any] = {"present": False, "overlapping_event_count": 0}
    audio_emb: np.ndarray | None = None
    birdnet_preds: list[dict[str, Any]] = []
    audio_sub_events: list[dict[str, Any]] = []
    spectrogram_url = None
    pcen_url = None

    if audio_path and Path(audio_path).exists():
        y_dsp, sr_dsp = load_audio_safe(audio_path, target_sr=None, max_duration_s=45.0)
        if sr_dsp > CONFIG.sr_dsp_cap:
            from canopy.audio.dsp import resample_array

            y_dsp = resample_array(y_dsp, sr_dsp, CONFIG.sr_dsp_cap)
            sr_dsp = CONFIG.sr_dsp_cap

        dsp_feats, p_clean, freqs, times = compute_audio_dsp(
            y_dsp, sr_dsp, render_key=obs_id if generate_visuals else None
        )
        sub_ev_objs, overlap_detected = segment_overlapping_events(y_dsp, sr_dsp, p_clean, freqs, times)
        emb_res = ACOUSTIC_EMBEDDER.embed_waveform(y_dsp, sr_dsp)
        audio_emb = emb_res.embedding_1024
        birdnet_preds = emb_res.birdnet_top_species
        spectrogram_url = dsp_feats.spectrogram_url
        pcen_url = dsp_feats.pcen_spectrogram_url

        audio_diag = {
            **dsp_feats.to_dict(),
            "yamnet_bio_prob": emb_res.yamnet_bio_prob,
            "yamnet_noise_prob": emb_res.yamnet_noise_prob,
            "yamnet_threat_prob": emb_res.yamnet_threat_prob,
            "top_audioset_labels": emb_res.top_audioset_labels,
            "birdnet_top_species": birdnet_preds,
            "overlap_detected": overlap_detected,
            "overlapping_event_count": len(sub_ev_objs),
        }

        # Score each separated frequency-band sub-event independently
        for ev in sub_ev_objs:
            ev_emb_res = ACOUSTIC_EMBEDDER.embed_waveform(ev.waveform_slice, sr_dsp)
            ev_taxon = None
            ev_conf = 0.5
            ev_gate = "UNFAMILIAR_BIOLOGICAL"
            ev_ood = 2.0
            top_bn = ev_emb_res.birdnet_top_species[0] if ev_emb_res.birdnet_top_species else None
            if top_bn is not None and float(top_bn["prob"]) >= 0.35:
                ev_taxon = top_bn["scientific_name"]
                ev_conf = float(top_bn["prob"])
                ev_gate = "KNOWN_SPECIES"
                ev_ood = 1.0
            elif audio_protos is not None and len(species_rows) > 0:
                ap_norms = np.linalg.norm(audio_protos, axis=1)
                valid_mask = ap_norms > 1e-6
                if np.any(valid_mask):
                    sims = np.full(len(species_rows), -np.inf, dtype=np.float32)
                    sims[valid_mask] = audio_protos[valid_mask] @ ev_emb_res.embedding_1024
                    best_i = int(np.argmax(sims))
                    ev_conf = round(float(max(0.0, sims[best_i])), 4)
                    if ev_conf >= 0.62:
                        ev_taxon = species_rows[best_i]["scientific_name"]
                        ev_gate = "KNOWN_SPECIES"
                        ev_ood = round((1.0 - ev_conf) * 3.0, 4)

            audio_sub_events.append(
                {
                    "sub_event_id": f"{obs_id}-AB{ev.event_index}",
                    "modality": "AUDIO_BAND",
                    **ev.to_meta(),
                    "predicted_taxon": ev_taxon,
                    "gate_status": ev_gate,
                    "confidence": round(ev_conf, 4),
                    "ood_distance": round(ev_ood, 4),
                }
            )
    elif tab_signals.get("has_tabular_acoustic"):
        audio_diag = {
            "present": True,
            "snr_active_db": tab_signals.get("snr_db") or 10.0,
            "ndsi": tab_signals.get("ndsi") or 0.1,
            "aci_norm": tab_signals.get("aci_norm") or 0.3,
            "yamnet_bio_prob": 0.70 if (tab_signals.get("ndsi") or 0.0) > -0.2 else 0.15,
            "yamnet_noise_prob": 0.15 if (tab_signals.get("ndsi") or 0.0) > -0.2 else 0.80,
            "yamnet_threat_prob": 0.0,
            "overlapping_event_count": 0,
        }

    # --- 2. VISION PROCESSING ---
    vision_diag: dict[str, Any] = {"present": False, "roi_count": 0}
    vision_emb: np.ndarray | None = None
    vision_sub_events: list[dict[str, Any]] = []
    dehazed_url = None
    annotated_url = None
    neglabel_res: tuple[float, float] | None = None
    max_roi_conf = 0.0

    if image_path and Path(image_path).exists():
        img_rgb = load_image_rgb(image_path)
        vis_q, _ = compute_visual_quality(img_rgb, render_key=obs_id if generate_visuals else None)
        dehazed_url = vis_q.dehazed_image_url
        rois, fg_saliency, annotated_url = ROI_DETECTOR.detect(
            img_rgb, render_key=obs_id if generate_visuals else None
        )
        full_emb = VISION_EMBEDDER.encode_image(img_rgb)
        neglabel_res = VISION_EMBEDDER.neglabel_bio_vs_artefact(full_emb)

        animal_rois = [r for r in rois if r.category == "ANIMAL"]
        threat_rois = [r for r in rois if r.category == "THREAT_HUMAN"]

        roi_embeddings: list[np.ndarray] = []
        for r in animal_rois:
            r_emb = VISION_EMBEDDER.encode_roi_with_context(
                r.crop_rgb if r.crop_rgb is not None else img_rgb,
                full_emb,
                total_rois=len(animal_rois),
            )
            roi_embeddings.append(r_emb)
            max_roi_conf = max(max_roi_conf, r.confidence)

            roi_taxon = None
            roi_conf = 0.45
            roi_gate = "UNFAMILIAR_BIOLOGICAL"
            roi_ood = 2.2
            if vision_protos is not None and len(species_rows) > 0:
                v_sims = vision_protos @ r_emb
                best_vi = int(np.argmax(v_sims))
                raw_sim = float(v_sims[best_vi])
                roi_conf = round(
                    float(1.0 / (1.0 + np.exp(-(raw_sim - VISION_ROI_SIGMOID_CENTER) / SIGMA_VISION))),
                    4,
                )
                roi_ood = round((1.0 - roi_conf) * 4.5, 4)
                if roi_conf >= CONFIG.tau_known:
                    roi_taxon = species_rows[best_vi]["scientific_name"]
                    roi_gate = "KNOWN_SPECIES"

            vision_sub_events.append(
                {
                    "sub_event_id": f"{obs_id}-VR{r.roi_index}",
                    "modality": "VISION_ROI",
                    "event_index": r.roi_index,
                    "bbox_norm": r.bbox_norm,
                    "roi_confidence": r.confidence,
                    "sharpness_score": vis_q.sharpness_score,
                    "predicted_taxon": roi_taxon,
                    "gate_status": roi_gate,
                    "confidence": roi_conf,
                    "ood_distance": roi_ood,
                }
            )

        if roi_embeddings:
            # Primary observation embedding uses highest-ranked ROI
            vision_emb = roi_embeddings[0]
            neglabel_res = VISION_EMBEDDER.neglabel_bio_vs_artefact(vision_emb)
        elif neglabel_res[0] > neglabel_res[1] + 0.03:
            # BioCLIP Animalia presence strongly beats NegLabel foliage even if COCO detector missed exotic taxon
            vision_emb = full_emb
            max_roi_conf = max(fg_saliency, 0.72)
        elif fg_saliency >= 0.22 and neglabel_res[0] > neglabel_res[1]:
            vision_emb = full_emb
            max_roi_conf = fg_saliency
        else:
            vision_emb = full_emb

        eff_roi_count = len(animal_rois)
        if eff_roi_count == 0 and neglabel_res[0] > neglabel_res[1] + 0.03 and vis_q.haze_fog_index < 0.70:
            eff_roi_count = 1

        vision_diag = {
            **vis_q.to_dict(),
            "roi_count": eff_roi_count,
            "threat_roi_detected": len(threat_rois) > 0,
            "fg_saliency": fg_saliency,
            "max_roi_conf": round(max_roi_conf, 4),
            "neglabel_bio_sim": neglabel_res[0],
            "neglabel_artefact_sim": neglabel_res[1],
            "annotated_image_url": annotated_url,
        }
    elif tab_signals.get("has_tabular_vision"):
        vision_diag = {
            "present": True,
            "sharpness_score": tab_signals.get("sharpness_score") or 0.70,
            "haze_fog_index": tab_signals.get("haze_fog_index") or 0.20,
            "exposure_score": tab_signals.get("exposure_score") or 0.75,
            "roi_count": 1,
            "fg_saliency": 0.65,
            "max_roi_conf": 0.70,
        }
        max_roi_conf = 0.70

    # --- 3. RELIABILITY & BIO PURITY ---
    alpha_a = compute_audio_reliability(
        bool(audio_diag.get("present")),
        audio_diag.get("snr_active_db"),
        audio_diag.get("ndsi"),
        audio_diag.get("yamnet_bio_prob"),
        audio_diag.get("aci_norm"),
    )
    alpha_v = compute_vision_reliability(
        bool(vision_diag.get("present")),
        vision_diag.get("sharpness_score"),
        vision_diag.get("haze_fog_index"),
        vision_diag.get("max_roi_conf"),
        vision_diag.get("exposure_score"),
    )

    bio_terms: list[float] = []
    if audio_diag.get("present"):
        snr_term = float(np.clip((float(audio_diag.get("snr_active_db", 0.0)) + 2.0) / 18.0, 0.0, 1.0))
        ndsi_term = float(np.clip((float(audio_diag.get("ndsi", 0.0)) + 0.5) / 1.2, 0.0, 1.0))
        yam_term = float(audio_diag.get("yamnet_bio_prob", 0.5))
        bio_terms.append(0.40 * snr_term + 0.30 * ndsi_term + 0.30 * yam_term)
    if vision_diag.get("present"):
        roi_term = 0.85 if int(vision_diag.get("roi_count", 0)) > 0 else float(vision_diag.get("fg_saliency", 0.0))
        neg_bonus = 0.15 if (neglabel_res and neglabel_res[0] >= neglabel_res[1]) else 0.0
        bio_terms.append(float(np.clip(roi_term + neg_bonus, 0.0, 1.0)))
    bio_purity = round(float(max(bio_terms)) if bio_terms else 0.5, 4)

    # --- 4. MULTIMODAL FUSION & 4-WAY OPEN-SET GATE ---
    metadata = {
        "elevation_m": elevation_m,
        "habitat": habitat,
        "captured_hour": captured_hour,
        "imputed_fields": imputed_fields,
    }
    fusion = fuse_modalities(
        species_rows=species_rows,
        audio_emb=audio_emb,
        vision_emb=vision_emb,
        audio_protos=audio_protos,
        vision_protos=vision_protos,
        alpha_a=alpha_a,
        alpha_v=alpha_v,
        metadata=metadata,
        birdnet_preds=birdnet_preds,
        tabular_signals=tab_signals,
    )
    gate_res = evaluate_4way_gate(
        fusion=fusion,
        bio_purity=bio_purity,
        audio_diag=audio_diag,
        vision_diag=vision_diag,
        neglabel_bio_vs_artefact=neglabel_res,
        vision_emb=vision_emb,
        audio_emb=audio_emb,
        taxonomic_anchors=anchors,
        calibrator=calibrator,
        tabular_signals=tab_signals,
    )

    eco_best = fusion["eco_best"]
    cons_status = "LC"
    if gate_res["predicted_taxon_id"] and fusion.get("top_species_row"):
        cons_status = str(fusion["top_species_row"].get("conservation_status", "LC"))

    priority_score, prio_breakdown = compute_priority_score(
        gate_status=gate_res["gate_status"],
        gate_substatus=gate_res["gate_substatus"],
        ood_distance=gate_res["ood_distance"],
        ood_threshold_d95=gate_res["ood_threshold_d95"],
        bio_purity=bio_purity,
        eco_plausibility=float(eco_best["eco_plausibility"]),
        metadata_skipped=bool(eco_best.get("metadata_skipped", False)),
        cluster_member_count=1,
        conservation_status=cons_status,
        conflict_flag=bool(fusion["conflict_flag"]),
        weights=priority_weights,
    )

    all_sub_events = audio_sub_events + vision_sub_events
    xai_evidence = {
        "audio_sim_top1": fusion.get("audio_sim_top1"),
        "vision_sim_top1": fusion.get("vision_sim_top1"),
        "fused_s_max": fusion["s_max"],
        "fused_s_second": fusion["s_second"],
        "margin": fusion["margin"],
        "ood_distance": gate_res["ood_distance"],
        "ood_threshold_d95": gate_res["ood_threshold_d95"],
        "conformal_set_size": gate_res["conformal_set_size"],
        "conformal_qhat": gate_res["conformal_qhat"],
        "modal_divergence": fusion["modal_divergence"],
        "metadata_skipped": bool(eco_best.get("metadata_skipped", False)),
        "metadata_note": eco_best.get("reason"),
        "ecological_breakdown": eco_best.get("breakdown", {}),
        "top_candidates": fusion["top_candidates"],
        "taxonomic_backoff_chain": gate_res["taxonomic_backoff_chain"],
        "audio_diagnostics": audio_diag,
        "vision_diagnostics": vision_diag,
        "decision_rationale": gate_res["decision_rationale"],
    }

    det_id = f"DET-{uuid.uuid4().hex[:10].upper()}"
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    result = {
        "det_id": det_id,
        "obs_id": obs_id,
        "seq_id": obs_record.get("seq_id"),
        "site_id": site_id,
        "captured_at": captured_at,
        "elevation_m": elevation_m,
        "habitat": habitat,
        "source_split": str(obs_record.get("source_split", "field")),
        "imputed_fields": imputed_fields,
        "modality_mode": fusion["modality_mode"],
        "gate_status": gate_res["gate_status"],
        "gate_substatus": gate_res["gate_substatus"],
        "predicted_taxon": gate_res["predicted_taxon"],
        "predicted_common_name": gate_res["predicted_common_name"],
        "predicted_taxon_id": gate_res["predicted_taxon_id"],
        "taxonomic_backoff_rank": gate_res["taxonomic_backoff_rank"],
        "taxonomic_backoff_label": gate_res["taxonomic_backoff_label"],
        "taxonomic_backoff_score": gate_res["taxonomic_backoff_score"],
        "confidence": gate_res["confidence"],
        "s_max": fusion["s_max"],
        "s_second": fusion["s_second"],
        "ood_distance": gate_res["ood_distance"],
        "eco_plausibility": float(eco_best["eco_plausibility"]),
        "audio_reliability": float(fusion["alpha_a"]),
        "vision_reliability": float(fusion["alpha_v"]),
        "bio_purity": bio_purity,
        "conflict_flag": bool(fusion["conflict_flag"]),
        "conflict_reason": fusion.get("conflict_reason"),
        "priority_score": priority_score,
        "priority_breakdown": prio_breakdown,
        "sub_events": all_sub_events,
        "xai_evidence": xai_evidence,
        "dossier_text": None,
        "dossier_source": "PENDING",
        "cluster_id": None,
        "umap_x": None,
        "umap_y": None,
        "audio_url": _to_media_url(audio_path),
        "image_url": _to_media_url(image_path),
        "dehazed_image_url": dehazed_url,
        "annotated_image_url": annotated_url,
        "spectrogram_url": spectrogram_url,
        "pcen_spectrogram_url": pcen_url,
        "created_at": created_at,
    }
    offline_dos = build_offline_dossier(result)
    result["dossier_text"] = offline_dos["dossier_text"]
    result["dossier_source"] = offline_dos["dossier_source"]

    if persist:
        _persist_observation_and_detection(obs_record, result, audio_emb, vision_emb, db_path)

    return result


def _to_media_url(fpath: str | None) -> str | None:
    if not fpath:
        return None
    p = Path(fpath).resolve()
    from canopy.config import DATA_DIR

    try:
        rel = p.relative_to(DATA_DIR.resolve())
        return "/media/" + rel.as_posix()
    except ValueError:
        return None


def _persist_observation_and_detection(
    obs_record: dict[str, Any],
    det: dict[str, Any],
    audio_emb: np.ndarray | None,
    vision_emb: np.ndarray | None,
    db_path: Path | None,
) -> None:
    with transaction(db_path) as conn:
        conn.execute(
            """
            INSERT INTO observations (
                obs_id, seq_id, site_id, captured_at, captured_hour, elevation_m, habitat,
                lat, lon, audio_path, image_path, tabular_features_json,
                raw_species_label, canonical_species_label, label_conflict_flag,
                dedup_hash, image_dhash, audio_fingerprint_vec, is_duplicate, duplicate_of_obs_id,
                imputed_fields_json, source_split, source_license, source_url, ingest_batch_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(obs_id) DO UPDATE SET
                seq_id = excluded.seq_id,
                site_id = excluded.site_id,
                captured_at = excluded.captured_at,
                captured_hour = excluded.captured_hour,
                elevation_m = excluded.elevation_m,
                habitat = excluded.habitat,
                lat = excluded.lat,
                lon = excluded.lon,
                audio_path = excluded.audio_path,
                image_path = excluded.image_path,
                tabular_features_json = excluded.tabular_features_json,
                raw_species_label = excluded.raw_species_label,
                canonical_species_label = excluded.canonical_species_label,
                label_conflict_flag = excluded.label_conflict_flag,
                dedup_hash = excluded.dedup_hash,
                image_dhash = excluded.image_dhash,
                audio_fingerprint_vec = excluded.audio_fingerprint_vec,
                is_duplicate = excluded.is_duplicate,
                duplicate_of_obs_id = excluded.duplicate_of_obs_id,
                imputed_fields_json = excluded.imputed_fields_json,
                source_split = excluded.source_split,
                source_license = excluded.source_license,
                source_url = excluded.source_url,
                ingest_batch_id = excluded.ingest_batch_id
            """,
            (
                det["obs_id"],
                obs_record.get("seq_id") or f"SEQ-{det['obs_id']}",
                det["site_id"],
                det["captured_at"],
                int(obs_record.get("captured_hour") if obs_record.get("captured_hour") is not None else 12),
                det["elevation_m"],
                det["habitat"],
                obs_record.get("lat"),
                obs_record.get("lon"),
                obs_record.get("audio_path"),
                obs_record.get("image_path"),
                json.dumps(obs_record.get("tabular_features") or {}),
                obs_record.get("raw_species_label"),
                obs_record.get("canonical_species_label"),
                int(obs_record.get("label_conflict_flag", 0)),
                str(obs_record.get("dedup_hash") or det["obs_id"]),
                obs_record.get("image_dhash"),
                obs_record.get("audio_fingerprint_blob"),
                int(obs_record.get("is_duplicate", 0)),
                obs_record.get("duplicate_of_obs_id"),
                json.dumps(det["imputed_fields"]),
                det["source_split"],
                str(obs_record.get("source_license") or "CC-BY-4.0"),
                obs_record.get("source_url"),
                obs_record.get("ingest_batch_id"),
            ),
        )
        existing_det = conn.execute(
            "SELECT det_id FROM detections WHERE obs_id = ?",
            (det["obs_id"],),
        ).fetchone()
        effective_det_id = str(existing_det["det_id"]) if existing_det is not None else det["det_id"]
        det["det_id"] = effective_det_id

        conn.execute(
            """
            INSERT INTO detections (
                det_id, obs_id, modality_mode, gate_status, gate_substatus,
                predicted_taxon, predicted_taxon_id, taxonomic_backoff_rank, taxonomic_backoff_label,
                taxonomic_backoff_score, confidence, s_max, s_second, ood_distance,
                eco_plausibility, audio_reliability, vision_reliability, bio_purity,
                conflict_flag, conflict_reason, priority_score, priority_breakdown_json,
                sub_events_json, xai_evidence_json, dossier_text, dossier_source,
                spectrogram_url, dehazed_image_url, annotated_image_url,
                audio_embed_vec, vision_embed_vec, model_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(obs_id) DO UPDATE SET
                modality_mode = excluded.modality_mode,
                gate_status = excluded.gate_status,
                gate_substatus = excluded.gate_substatus,
                predicted_taxon = excluded.predicted_taxon,
                predicted_taxon_id = excluded.predicted_taxon_id,
                taxonomic_backoff_rank = excluded.taxonomic_backoff_rank,
                taxonomic_backoff_label = excluded.taxonomic_backoff_label,
                taxonomic_backoff_score = excluded.taxonomic_backoff_score,
                confidence = excluded.confidence,
                s_max = excluded.s_max,
                s_second = excluded.s_second,
                ood_distance = excluded.ood_distance,
                eco_plausibility = excluded.eco_plausibility,
                audio_reliability = excluded.audio_reliability,
                vision_reliability = excluded.vision_reliability,
                bio_purity = excluded.bio_purity,
                conflict_flag = excluded.conflict_flag,
                conflict_reason = excluded.conflict_reason,
                priority_score = excluded.priority_score,
                priority_breakdown_json = excluded.priority_breakdown_json,
                sub_events_json = excluded.sub_events_json,
                xai_evidence_json = excluded.xai_evidence_json,
                dossier_text = excluded.dossier_text,
                dossier_source = excluded.dossier_source,
                spectrogram_url = excluded.spectrogram_url,
                dehazed_image_url = excluded.dehazed_image_url,
                annotated_image_url = excluded.annotated_image_url,
                audio_embed_vec = excluded.audio_embed_vec,
                vision_embed_vec = excluded.vision_embed_vec,
                model_version = excluded.model_version,
                created_at = excluded.created_at
            """,
            (
                effective_det_id,
                det["obs_id"],
                det["modality_mode"],
                det["gate_status"],
                det["gate_substatus"],
                det["predicted_taxon"],
                det["predicted_taxon_id"],
                det["taxonomic_backoff_rank"],
                det["taxonomic_backoff_label"],
                det["taxonomic_backoff_score"],
                det["confidence"],
                det["s_max"],
                det["s_second"],
                det["ood_distance"],
                det["eco_plausibility"],
                det["audio_reliability"],
                det["vision_reliability"],
                det["bio_purity"],
                int(det["conflict_flag"]),
                det["conflict_reason"],
                det["priority_score"],
                json.dumps(det["priority_breakdown"]),
                json.dumps(det["sub_events"]),
                json.dumps(det["xai_evidence"]),
                det["dossier_text"],
                det["dossier_source"],
                det["spectrogram_url"],
                det["dehazed_image_url"],
                det["annotated_image_url"],
                pack_vector(audio_emb),
                pack_vector(vision_emb),
                CONFIG.model_version,
                det["created_at"],
            ),
        )
        new_sub_ids = [ev["sub_event_id"] for ev in det["sub_events"]]
        if new_sub_ids:
            ph = ",".join("?" for _ in new_sub_ids)
            conn.execute(
                f"DELETE FROM sub_events WHERE det_id = ? AND sub_event_id NOT IN ({ph})",
                (effective_det_id, *new_sub_ids),
            )
        else:
            conn.execute("DELETE FROM sub_events WHERE det_id = ?", (effective_det_id,))

        for ev in det["sub_events"]:
            bbox = ev.get("bbox_norm") or (None, None, None, None)
            conn.execute(
                """
                INSERT INTO sub_events (
                    sub_event_id, det_id, obs_id, modality, event_index,
                    t_start_s, t_end_s, f_min_hz, f_max_hz, band_label, band_snr_db,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2, roi_confidence, sharpness_score,
                    predicted_taxon, gate_status, confidence, ood_distance
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sub_event_id) DO UPDATE SET
                    det_id = excluded.det_id,
                    obs_id = excluded.obs_id,
                    modality = excluded.modality,
                    event_index = excluded.event_index,
                    t_start_s = excluded.t_start_s,
                    t_end_s = excluded.t_end_s,
                    f_min_hz = excluded.f_min_hz,
                    f_max_hz = excluded.f_max_hz,
                    band_label = excluded.band_label,
                    band_snr_db = excluded.band_snr_db,
                    bbox_x1 = excluded.bbox_x1,
                    bbox_y1 = excluded.bbox_y1,
                    bbox_x2 = excluded.bbox_x2,
                    bbox_y2 = excluded.bbox_y2,
                    roi_confidence = excluded.roi_confidence,
                    sharpness_score = excluded.sharpness_score,
                    predicted_taxon = excluded.predicted_taxon,
                    gate_status = excluded.gate_status,
                    confidence = excluded.confidence,
                    ood_distance = excluded.ood_distance
                """,
                (
                    ev["sub_event_id"],
                    effective_det_id,
                    det["obs_id"],
                    ev["modality"],
                    int(ev["event_index"]),
                    ev.get("t_start_s"),
                    ev.get("t_end_s"),
                    ev.get("f_min_hz"),
                    ev.get("f_max_hz"),
                    ev.get("band_label"),
                    ev.get("band_snr_db"),
                    bbox[0],
                    bbox[1],
                    bbox[2],
                    bbox[3],
                    ev.get("roi_confidence"),
                    ev.get("sharpness_score"),
                    ev.get("predicted_taxon"),
                    ev["gate_status"],
                    ev["confidence"],
                    ev["ood_distance"],
                ),
            )


def recluster_observations(
    *,
    include_gates: tuple[str, ...] = ("UNFAMILIAR_BIOLOGICAL", "AMBIGUOUS"),
    run_ssl_adaptation: bool = False,
    min_cluster_size: int = 3,
    time_link_window_min: int = 30,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Run PCA-32 + HDBSCAN discovery + UMAP-2D coordinates over unfamiliar/unlabelled pool."""
    if run_ssl_adaptation and CONFIG.eval_frozen_mode:
        run_ssl_adaptation = False

    conn = get_connection(db_path)
    placeholders = ",".join("?" for _ in include_gates)
    rows = conn.execute(
        f"""
        SELECT d.*, o.site_id, o.captured_at, o.seq_id, o.source_split
        FROM detections d
        JOIN observations o ON d.obs_id = o.obs_id
        WHERE o.is_duplicate = 0
          AND (d.gate_status IN ({placeholders}) OR o.source_split = 'unlabelled')
          AND d.gate_status != 'NOISE_ARTEFACT'
        ORDER BY o.captured_at
        """,
        tuple(include_gates),
    ).fetchall()

    if not rows:
        return {
            "clusters_created": 0,
            "biological_candidates": 0,
            "artefact_clusters": 0,
            "cross_modal_links_found": 0,
            "projection_method": "PCA_FALLBACK",
            "ssl_adapted": False,
            "ssl_gamma_used": 0.0,
            "silhouette_pre_ssl": None,
            "silhouette_post_ssl": None,
            "reverted_to_frozen": False,
        }

    records: list[dict[str, Any]] = []
    raw_vecs: list[np.ndarray] = []
    for r in rows:
        rd = dict(r)
        xai = json.loads(rd.get("xai_evidence_json") or "{}")
        ad = xai.get("audio_diagnostics") or {}
        vd = xai.get("vision_diagnostics") or {}
        sub_evs = json.loads(rd.get("sub_events_json") or "[]")
        peak_freq_hz = ad.get("peak_freq_hz")
        if peak_freq_hz is None and isinstance(sub_evs, list):
            audio_bands = [
                ev for ev in sub_evs
                if isinstance(ev, dict)
                and ev.get("modality") == "AUDIO_BAND"
                and ev.get("f_min_hz") is not None
                and ev.get("f_max_hz") is not None
            ]
            if audio_bands:
                strongest = max(audio_bands, key=lambda e: float(e.get("band_snr_db") or 0.0))
                peak_freq_hz = 0.5 * (float(strongest["f_min_hz"]) + float(strongest["f_max_hz"]))
        static_bg_corr = vd.get("static_bg_corr")
        if static_bg_corr is None:
            static_bg_corr = ad.get("static_bg_corr")
        if static_bg_corr is None:
            static_bg_corr = xai.get("static_bg_corr")
        v_emb = unpack_vector(rd.get("vision_embed_vec"))
        a_emb = unpack_vector(rd.get("audio_embed_vec"))
        # Unified normalized joint feature vector (512-v + 1024-a -> 1536-d)
        v_part = v_emb if v_emb is not None and v_emb.shape[0] == 512 else np.zeros(512, dtype=np.float32)
        a_part = a_emb if a_emb is not None and a_emb.shape[0] == 1024 else np.zeros(1024, dtype=np.float32)
        joint = np.concatenate([v_part, a_part]).astype(np.float32)
        jn = float(np.linalg.norm(joint))
        if jn > 1e-12:
            joint /= jn
        raw_vecs.append(joint)
        records.append(
            {
                **rd,
                "snr_db": ad.get("snr_active_db"),
                "aci_norm": ad.get("aci_norm"),
                "ndsi": ad.get("ndsi"),
                "tonality": ad.get("tonality"),
                "peak_freq_hz": peak_freq_hz,
                "static_bg_corr": static_bg_corr,
                "yamnet_bio_prob": ad.get("yamnet_bio_prob"),
                "roi_conf": vd.get("max_roi_conf"),
            }
        )

    mat = np.stack(raw_vecs, axis=0)
    ssl_adapted = False
    ssl_gamma = 0.0
    sil_pre = None
    sil_post = None
    reverted = False
    cluster_input = mat

    if run_ssl_adaptation and mat.shape[0] >= 8:
        from sklearn.decomposition import PCA

        from canopy.discovery.clusterer import _run_hdbscan

        adapter = SSLDomainAdapter(in_dim=mat.shape[1], out_dim=128)
        seq_groups: dict[str, list[int]] = {}
        for idx, rec in enumerate(records):
            seq_groups.setdefault(str(rec.get("seq_id") or idx), []).append(idx)
        pairs: list[tuple[int, int]] = []
        for idxs in seq_groups.values():
            if len(idxs) >= 2:
                for a, b in zip(idxs[:-1], idxs[1:]):
                    pairs.append((a, b))
        x_norm = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)
        n_pca = min(32, x_norm.shape[0], x_norm.shape[1])
        if x_norm.shape[1] > 32 and x_norm.shape[0] >= 4:
            pre_feats = PCA(n_components=n_pca, random_state=42).fit_transform(x_norm).astype(np.float32)
            pre_feats /= np.linalg.norm(pre_feats, axis=1, keepdims=True) + 1e-12
        else:
            pre_feats = x_norm
        eff_min_size = max(2, min(min_cluster_size, max(2, x_norm.shape[0] // 2)))
        pseudo_labels = _run_hdbscan(
            pre_feats,
            min_cluster_size=eff_min_size,
            min_samples=min(CONFIG.hdbscan_min_samples, eff_min_size),
        )
        res_ssl = adapter.fit_unlabelled(mat, pair_indices=pairs, pseudo_labels=pseudo_labels)
        sil_pre = res_ssl.get("silhouette_pre")
        sil_post = res_ssl.get("silhouette_post")
        reverted = bool(res_ssl.get("reverted", False))
        ssl_gamma = float(res_ssl.get("gamma", 0.0))
        if not reverted and ssl_gamma > 0.0:
            cluster_input = adapter.transform(mat)
            ssl_adapted = True
            adapter.save()

    res = cluster_unfamiliar_observations(
        records=records,
        embeddings=cluster_input,
        min_cluster_size=min_cluster_size,
        min_samples=CONFIG.hdbscan_min_samples,
        time_link_window_min=time_link_window_min,
    )

    with transaction(db_path) as wconn:
        wconn.execute("DELETE FROM cross_modal_links")
        wconn.execute("UPDATE detections SET cluster_id = NULL, umap_x = NULL, umap_y = NULL")
        wconn.execute("DELETE FROM discovery_clusters")

        for clu in res["clusters"]:
            wconn.execute(
                """
                INSERT INTO discovery_clusters (
                    cluster_id, cluster_label, modality_origin, classification, member_count,
                    site_spread, dominant_taxonomic_anchor, dominant_anchor_score,
                    cross_modal_linked, linked_cluster_id, mean_priority_score,
                    mean_snr, mean_aci, mean_ndsi, static_bg_corr, temporal_spread_hours,
                    centroid_umap_x, centroid_umap_y, centroid_vec, artefact_diagnostics_json,
                    summary_text, ssl_adapted
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clu["cluster_id"],
                    clu["cluster_label"],
                    clu["modality_origin"],
                    clu["classification"],
                    clu["member_count"],
                    clu["site_spread"],
                    clu["dominant_taxonomic_anchor"],
                    clu["dominant_anchor_score"],
                    int(clu["cross_modal_linked"]),
                    clu["linked_cluster_id"],
                    clu["mean_priority_score"],
                    clu["mean_snr"],
                    clu["mean_aci"],
                    clu["mean_ndsi"],
                    clu["static_bg_corr"],
                    clu["temporal_spread_hours"],
                    clu["centroid_umap_x"],
                    clu["centroid_umap_y"],
                    pack_vector(clu["centroid_vec"]),
                    json.dumps(clu["artefact_diagnostics"]),
                    clu["summary_text"],
                    int(ssl_adapted),
                ),
            )

        for lnk in res["cross_modal_links"]:
            wconn.execute(
                """
                INSERT INTO cross_modal_links (
                    link_id, audio_cluster_id, vision_cluster_id, shared_sites_json,
                    co_occurrence_count, max_time_delta_min, link_confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lnk["link_id"],
                    lnk["audio_cluster_id"],
                    lnk["vision_cluster_id"],
                    json.dumps(lnk["shared_sites"]),
                    lnk["co_occurrence_count"],
                    lnk["max_time_delta_min"],
                    lnk["link_confidence"],
                ),
            )

        for idx, rec in enumerate(records):
            cid = res["obs_cluster_ids"][idx]
            ux, uy = float(res["coords_2d"][idx, 0]), float(res["coords_2d"][idx, 1])
            ssl_blob = pack_vector(cluster_input[idx]) if ssl_adapted else None
            wconn.execute(
                """
                UPDATE detections
                SET cluster_id = ?, umap_x = ?, umap_y = ?, projection_method = ?, ssl_fused_vec = ?
                WHERE det_id = ?
                """,
                (cid, round(ux, 4), round(uy, 4), res["projection_method"], ssl_blob, rec["det_id"]),
            )

    bio_cnt = sum(1 for c in res["clusters"] if c["classification"] == "BIOLOGICAL_CANDIDATE")
    art_cnt = sum(1 for c in res["clusters"] if c["classification"] == "ENV_ARTEFACT")
    return {
        "clusters_created": len(res["clusters"]),
        "biological_candidates": bio_cnt,
        "artefact_clusters": art_cnt,
        "cross_modal_links_found": len(res["cross_modal_links"]),
        "projection_method": res["projection_method"],
        "ssl_adapted": ssl_adapted,
        "ssl_gamma_used": ssl_gamma,
        "silhouette_pre_ssl": sil_pre,
        "silhouette_post_ssl": sil_post if sil_post is not None else res["silhouette"],
        "reverted_to_frozen": reverted,
    }

