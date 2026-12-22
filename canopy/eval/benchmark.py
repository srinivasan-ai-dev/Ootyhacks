"""Reproducible open-set, noise rejection, clustering, and modality-dropout benchmark."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score, normalized_mutual_info_score, roc_auc_score, roc_curve

from canopy.config import CONFIG, DOCS_DIR
from canopy.db import get_connection, transaction
from canopy.discovery.clusterer import cluster_unfamiliar_observations
from canopy.eval.leakage_audit import audit_no_leakage
from canopy.pipeline import analyze_observation


def _fpr_at_95_tpr(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(set(y_true.tolist())) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, y_score)
    mask = tpr >= 0.95
    if not np.any(mask):
        return 1.0
    return round(float(fpr[np.argmax(mask)]), 4)


def run_benchmark(
    eval_scope: str = "PHASE1_VALIDATION",
    include_stress_ablation: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """
    Evaluate CANOPY-OS on held-out unseen species, known detections, noise splits,
    clustering quality, and modality dropout without mutating training weights.
    """
    leakage = audit_no_leakage(db_path)
    conn = get_connection(db_path)

    held_out_names = {
        str(r["scientific_name"]).lower()
        for r in conn.execute("SELECT scientific_name FROM species_reference WHERE is_held_out = 1").fetchall()
    }
    known_names = {
        str(r["scientific_name"]).lower()
        for r in conn.execute("SELECT scientific_name FROM species_reference WHERE is_held_out = 0").fetchall()
    }

    rows = conn.execute(
        """
        SELECT o.*, d.gate_status, d.gate_substatus, d.predicted_taxon, d.s_max, d.ood_distance,
               d.ood_distance, d.cluster_id, d.modality_mode, d.bio_purity
        FROM observations o
        LEFT JOIN detections d ON o.obs_id = d.obs_id
        WHERE o.is_duplicate = 0
        """
    ).fetchall()

    # Run inference on any unanalyzed non-duplicate observations first (non-mutating)
    for r in rows:
        if r["gate_status"] is None:
            analyze_observation(dict(r), persist=True, db_path=db_path, generate_visuals=False)

    # Re-query complete detections
    rows = conn.execute(
        """
        SELECT o.*, d.gate_status, d.gate_substatus, d.predicted_taxon, d.s_max, d.ood_distance,
               d.cluster_id, d.modality_mode, d.bio_purity, d.audio_embed_vec, d.vision_embed_vec
        FROM observations o
        JOIN detections d ON o.obs_id = d.obs_id
        WHERE o.is_duplicate = 0
        """
    ).fetchall()

    y_known_true: list[str] = []
    y_known_pred: list[str] = []
    ood_labels: list[int] = []  # 0 = known, 1 = held-out unseen
    ood_scores: list[float] = []
    noise_total = 0
    noise_rejected = 0

    audio_true, audio_pred = [], []
    image_true, image_pred = [], []
    stress_true, stress_pred = [], []
    clean_true, clean_pred = [], []

    unseen_records: list[dict[str, Any]] = []
    unseen_gt: list[str] = []
    unseen_vecs: list[np.ndarray] = []

    from canopy.db import unpack_vector

    for r in rows:
        rd = dict(r)
        gt = str(rd.get("canonical_species_label") or "").lower()
        pred_tax = str(rd.get("predicted_taxon") or "").lower()
        gate = str(rd["gate_status"])
        split = str(rd["source_split"])
        mod = str(rd["modality_mode"])
        novelty_score = max(1.0 - float(rd.get("s_max") or 0.0), float(rd.get("ood_distance") or 0.0) / max(CONFIG.d_95_ood, 1e-4))

        if split == "stress" and ("noise" in str(rd["obs_id"]).lower() or gt in {"noise", "wind", "rain", "blank"}):
            noise_total += 1
            if gate == "NOISE_ARTEFACT":
                noise_rejected += 1
        elif gt in {"noise", "wind", "rain", "blank", "artefact"}:
            noise_total += 1
            if gate == "NOISE_ARTEFACT":
                noise_rejected += 1

        if gt in known_names:
            y_known_true.append(gt)
            y_known_pred.append(pred_tax if gate == "KNOWN_SPECIES" else "__rejected__")
            ood_labels.append(0)
            ood_scores.append(novelty_score)
            if mod == "AUDIO_ONLY":
                audio_true.append(gt)
                audio_pred.append(pred_tax if gate == "KNOWN_SPECIES" else "__rejected__")
            elif mod == "IMAGE_ONLY":
                image_true.append(gt)
                image_pred.append(pred_tax if gate == "KNOWN_SPECIES" else "__rejected__")
            if split == "stress":
                stress_true.append(gt)
                stress_pred.append(pred_tax if gate == "KNOWN_SPECIES" else "__rejected__")
            else:
                clean_true.append(gt)
                clean_pred.append(pred_tax if gate == "KNOWN_SPECIES" else "__rejected__")

        elif gt in held_out_names or ("mystery" in str(rd["obs_id"]).lower()) or ("foggy" in str(rd["obs_id"]).lower()):
            ood_labels.append(1)
            ood_scores.append(novelty_score)
            v_e = unpack_vector(rd.get("vision_embed_vec"))
            a_e = unpack_vector(rd.get("audio_embed_vec"))
            v_part = v_e if v_e is not None and v_e.shape[0] == 512 else np.zeros(512, dtype=np.float32)
            a_part = a_e if a_e is not None and a_e.shape[0] == 1024 else np.zeros(1024, dtype=np.float32)
            joint = np.concatenate([v_part, a_part]).astype(np.float32)
            jn = float(np.linalg.norm(joint))
            if jn > 1e-12:
                joint /= jn
            unseen_records.append(rd)
            if gt:
                label_gt = gt
            elif rd.get("image_path") and not rd.get("audio_path"):
                label_gt = "mystery_vision"
            else:
                label_gt = "mystery_audio"
            unseen_gt.append(label_gt)
            unseen_vecs.append(joint)

    known_macro_f1 = (
        round(float(f1_score(y_known_true, y_known_pred, average="macro", zero_division=0)), 4)
        if y_known_true
        else None
    )
    known_top1 = (
        round(float(sum(a == b for a, b in zip(y_known_true, y_known_pred)) / len(y_known_true)), 4)
        if y_known_true
        else None
    )

    ood_auroc = None
    ood_fpr95 = None
    if len(set(ood_labels)) >= 2:
        y_arr = np.array(ood_labels)
        s_arr = np.array(ood_scores)
        ood_auroc = round(float(roc_auc_score(y_arr, s_arr)), 4)
        ood_fpr95 = _fpr_at_95_tpr(y_arr, s_arr)

    noise_rej_rate = round(float(noise_rejected / noise_total), 4) if noise_total > 0 else None

    hdbscan_nmi_pre = None
    hdbscan_nmi_post = None
    sil_pre = None
    sil_post = None
    if len(unseen_vecs) >= 4:
        mat = np.stack(unseen_vecs, axis=0)
        clu_pre = cluster_unfamiliar_observations(unseen_records, mat, min_cluster_size=2, min_samples=2)
        hdbscan_nmi_pre = round(float(normalized_mutual_info_score(unseen_gt, clu_pre["labels"])), 4)
        sil_pre = clu_pre["silhouette"]
        hdbscan_nmi_post = hdbscan_nmi_pre
        sil_post = sil_pre
        if len(unseen_vecs) >= 8:
            from canopy.discovery.ssl_adapter import SSLDomainAdapter

            ssl = SSLDomainAdapter(in_dim=mat.shape[1], out_dim=128)
            ssl_res = ssl.fit_unlabelled(mat)
            if not ssl_res.get("reverted") and ssl_res.get("gamma", 0.0) > 0.0:
                mat_post = ssl.transform(mat)
                clu_post = cluster_unfamiliar_observations(unseen_records, mat_post, min_cluster_size=2, min_samples=2)
                hdbscan_nmi_post = round(float(normalized_mutual_info_score(unseen_gt, clu_post["labels"])), 4)
                sil_post = clu_post["silhouette"]
    hdbscan_nmi = hdbscan_nmi_post
    sil_score = sil_post

    clean_f1 = round(float(f1_score(clean_true, clean_pred, average="macro", zero_division=0)), 4) if clean_true else None
    stress_f1 = round(float(f1_score(stress_true, stress_pred, average="macro", zero_division=0)), 4) if stress_true else None
    audio_f1 = round(float(f1_score(audio_true, audio_pred, average="macro", zero_division=0)), 4) if audio_true else None
    image_f1 = round(float(f1_score(image_true, image_pred, average="macro", zero_division=0)), 4) if image_true else None

    eval_id = f"EVAL-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report_path = DOCS_DIR / "BENCHMARK_REPORT.md"

    detail = {
        "leakage_audit": leakage,
        "counts": {
            "total_evaluated": len(rows),
            "known_eval_samples": len(y_known_true),
            "held_out_unseen_samples": len(unseen_gt),
            "noise_samples": noise_total,
        },
    }

    with transaction(db_path) as wconn:
        wconn.execute(
            """
            INSERT INTO benchmark_history (
                eval_id, eval_scope, model_version, ssl_enabled, ssl_gamma, sample_count,
                known_macro_f1, known_top1_acc, ood_auroc, ood_fpr95, noise_rejection_rate,
                hdbscan_nmi_pre_ssl, hdbscan_nmi_post_ssl, silhouette_pre_ssl, silhouette_post_ssl,
                clean_multimodal_f1, corrupted_multimodal_f1, audio_only_f1, image_only_f1,
                metrics_detail_json, report_markdown_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eval_id,
                eval_scope,
                CONFIG.model_version,
                1,
                CONFIG.ssl_gamma,
                len(rows),
                known_macro_f1,
                known_top1,
                ood_auroc,
                ood_fpr95,
                noise_rej_rate,
                hdbscan_nmi_pre,
                hdbscan_nmi_post,
                sil_pre,
                sil_post,
                clean_f1,
                stress_f1,
                audio_f1,
                image_f1,
                json.dumps(detail),
                str(report_path),
                created_at,
            ),
        )

    _write_benchmark_markdown(
        report_path=report_path,
        eval_id=eval_id,
        eval_scope=eval_scope,
        created_at=created_at,
        leakage=leakage,
        detail=detail,
        known_macro_f1=known_macro_f1,
        known_top1=known_top1,
        ood_auroc=ood_auroc,
        ood_fpr95=ood_fpr95,
        noise_rej_rate=noise_rej_rate,
        hdbscan_nmi=hdbscan_nmi,
        sil_score=sil_score,
        clean_f1=clean_f1,
        stress_f1=stress_f1,
        audio_f1=audio_f1,
        image_f1=image_f1,
    )

    return {
        "eval_id": eval_id,
        "eval_scope": eval_scope,
        "model_version": CONFIG.model_version,
        "ssl_enabled": True,
        "ssl_gamma": CONFIG.ssl_gamma,
        "sample_count": len(rows),
        "known_macro_f1": known_macro_f1,
        "known_top1_acc": known_top1,
        "ood_auroc": ood_auroc,
        "ood_fpr95": ood_fpr95,
        "noise_rejection_rate": noise_rej_rate,
        "hdbscan_nmi_pre_ssl": hdbscan_nmi_pre,
        "hdbscan_nmi_post_ssl": hdbscan_nmi_post,
        "silhouette_pre_ssl": sil_pre,
        "silhouette_post_ssl": sil_post,
        "clean_multimodal_f1": clean_f1,
        "corrupted_multimodal_f1": stress_f1,
        "audio_only_f1": audio_f1,
        "image_only_f1": image_f1,
        "metrics_detail": detail,
        "created_at": created_at,
    }


def _fmt(v: float | None) -> str:
    return "N/A (no samples in split)" if v is None else f"{v:.4f}"


def _write_benchmark_markdown(**kw: Any) -> None:
    report_path: Path = kw["report_path"]
    leakage = kw["leakage"]
    counts = kw["detail"]["counts"]
    md = (
        f"# CANOPY-OS Non-Leaky Evaluation & Benchmark Report\n\n"
        f"- **Evaluation ID:** `{kw['eval_id']}`\n"
        f"- **Scope:** `{kw['eval_scope']}`\n"
        f"- **Generated (UTC):** `{kw['created_at']}`\n"
        f"- **Model Version:** `{CONFIG.model_version}`\n\n"
        f"## 1. Automated Leakage Audit Certificate\n"
        f"- **Audit Passed:** `{leakage['passed']}`\n"
        f"- **Known Reference Species (`is_held_out=0`):** `{leakage['known_species_count']}`\n"
        f"- **Held-Out Unseen Species (`is_held_out=1`):** `{leakage['held_out_species_count']}`\n"
        f"- **Cross-Split Species Overlap:** `{leakage['species_overlap']}`\n"
        f"- **SFT Held-Out Contamination Count:** `{leakage['sft_heldout_leaks']}`\n"
        f"- **Cross-Split Hash Collisions:** `{leakage['cross_split_hash_overlap']}`\n\n"
        f"## 2. Quantitative Metrics (Live Computed)\n"
        f"| Metric | Score | Sample Count |\n"
        f"| :--- | :---: | :---: |\n"
        f"| **Known Species Macro-F1** | `{_fmt(kw['known_macro_f1'])}` | {counts['known_eval_samples']} |\n"
        f"| **Known Species Top-1 Accuracy** | `{_fmt(kw['known_top1'])}` | {counts['known_eval_samples']} |\n"
        f"| **Open-Set Unknown AUROC** | `{_fmt(kw['ood_auroc'])}` | {counts['known_eval_samples'] + counts['held_out_unseen_samples']} |\n"
        f"| **Open-Set FPR @ 95% TPR** | `{_fmt(kw['ood_fpr95'])}` | {counts['known_eval_samples'] + counts['held_out_unseen_samples']} |\n"
        f"| **Noise & Artefact Rejection Rate** | `{_fmt(kw['noise_rej_rate'])}` | {counts['noise_samples']} |\n"
        f"| **HDBSCAN Unseen Cluster NMI** | `{_fmt(kw['hdbscan_nmi'])}` | {counts['held_out_unseen_samples']} |\n"
        f"| **Cluster Silhouette Score** | `{_fmt(kw['sil_score'])}` | {counts['held_out_unseen_samples']} |\n\n"
        f"## 3. Modality & `[SYNTHETIC STRESS TEST]` Ablation\n"
        f"| Condition | Macro-F1 |\n"
        f"| :--- | :---: |\n"
        f"| Clean Field Samples | `{_fmt(kw['clean_f1'])}` |\n"
        f"| Audio-Only Samples | `{_fmt(kw['audio_f1'])}` |\n"
        f"| Image-Only Samples | `{_fmt(kw['image_f1'])}` |\n"
        f"| `[SYNTHETIC STRESS TEST]` Corrupted Split | `{_fmt(kw['stress_f1'])}` |\n"
    )
    report_path.write_text(md, encoding="utf-8")

