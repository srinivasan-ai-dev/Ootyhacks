"""PCA-32 + HDBSCAN clustering, UMAP-2D projection, 4-check artefact filter & cross-modal linker."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from canopy.config import CONFIG


def _run_hdbscan(features: np.ndarray, min_cluster_size: int, min_samples: int) -> np.ndarray:
    """Use native hdbscan, falling back cleanly to sklearn.cluster.HDBSCAN -> DBSCAN."""
    n = features.shape[0]
    if n < max(3, min_cluster_size):
        return np.full(n, -1, dtype=int)

    try:
        import hdbscan as hdb_pkg

        clusterer = hdb_pkg.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min(min_samples, min_cluster_size),
            metric="euclidean",
        )
        return np.asarray(clusterer.fit_predict(features), dtype=int)
    except Exception:
        pass

    try:
        from sklearn.cluster import HDBSCAN as SkHDBSCAN

        clusterer = SkHDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min(min_samples, min_cluster_size),
            metric="euclidean",
        )
        return np.asarray(clusterer.fit_predict(features), dtype=int)
    except Exception:
        db = DBSCAN(eps=0.55, min_samples=min_cluster_size, metric="euclidean")
        return np.asarray(db.fit_predict(features), dtype=int)


def project_2d_coords(features: np.ndarray) -> tuple[np.ndarray, str]:
    """Project embeddings to 2D via UMAP (with deterministic PCA fallback for N < 15)."""
    n = features.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32), "PCA_FALLBACK"
    if n == 1:
        return np.array([[0.0, 0.0]], dtype=np.float32), "PCA_FALLBACK"
    if n < 15:
        n_comp = min(2, n, features.shape[1])
        coords = PCA(n_components=n_comp, random_state=42).fit_transform(features)
        if n_comp == 1:
            coords = np.hstack([coords, np.zeros((n, 1), dtype=np.float32)])
        return coords.astype(np.float32), "PCA_FALLBACK"

    try:
        import umap

        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=min(15, max(4, n // 3)),
            min_dist=0.15,
            metric="cosine",
            init="random" if n < 25 else "spectral",
            random_state=42,
        )
        coords = reducer.fit_transform(features)
        return np.asarray(coords, dtype=np.float32), "UMAP"
    except Exception:
        coords = PCA(n_components=2, random_state=42).fit_transform(features)
        return coords.astype(np.float32), "PCA_FALLBACK"


def evaluate_cluster_artefact_status(members: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """
    4-check biological vs environmental/sensor artefact classifier:
      (1) Stationary electrical hum (narrow peak variance + low ACI) or broadband rain
      (2) Static camera foliage triggers (high background static correlation at 1 site)
      (3) Single-sensor locked zero-variance artefact
      (4) Weak bio YAMNet + low ROI confidence across cluster
    """
    snrs = [float(m["snr_db"]) for m in members if m.get("snr_db") is not None]
    acis = [float(m["aci_norm"]) for m in members if m.get("aci_norm") is not None]
    ndsis = [float(m["ndsi"]) for m in members if m.get("ndsi") is not None]
    flats = [1.0 - float(m.get("tonality", 0.5)) for m in members if m.get("tonality") is not None]
    f_peaks = [float(m["peak_freq_hz"]) for m in members if m.get("peak_freq_hz") is not None]
    bg_corrs = [float(m["static_bg_corr"]) for m in members if m.get("static_bg_corr") is not None]
    yam_bios = [float(m["yamnet_bio_prob"]) for m in members if m.get("yamnet_bio_prob") is not None]
    roi_confs = [float(m["roi_conf"]) for m in members if m.get("roi_conf") is not None]

    mean_snr = float(np.mean(snrs)) if snrs else None
    mean_aci = float(np.mean(acis)) if acis else None
    mean_ndsi = float(np.mean(ndsis)) if ndsis else None
    mean_flat = float(np.mean(flats)) if flats else None
    sigma_f = float(np.std(f_peaks)) if len(f_peaks) >= 2 else None
    mean_bg = float(np.mean(bg_corrs)) if bg_corrs else None
    mean_yam_bio = float(np.mean(yam_bios)) if yam_bios else None
    mean_roi = float(np.mean(roi_confs)) if roi_confs else None

    sites = {str(m.get("site_id", "unknown")) for m in members}
    site_spread = len(sites)

    hours: list[float] = []
    for m in members:
        ts = m.get("captured_at")
        if ts:
            try:
                dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                hours.append(dt.timestamp() / 3600.0)
            except Exception:
                pass
    temporal_spread_h = float(max(hours) - min(hours)) if len(hours) >= 2 else 0.0

    reasons: list[str] = []
    if sigma_f is not None and sigma_f < 25.0 and mean_aci is not None and mean_aci < 0.12:
        reasons.append("stationary_narrowband_hum")
    if mean_flat is not None and mean_flat > 0.65 and mean_ndsi is not None and mean_ndsi < -0.20:
        reasons.append("broadband_rain_or_wind")
    if mean_bg is not None and mean_bg > 0.92 and site_spread == 1:
        reasons.append("static_camera_foliage")
    if (
        (mean_yam_bio is not None and mean_yam_bio < 0.25)
        and (mean_roi is None or mean_roi < 0.25)
        and (mean_aci is None or mean_aci < 0.15)
    ):
        reasons.append("low_bio_evidence_across_modalities")

    classification = "ENV_ARTEFACT" if reasons else "BIOLOGICAL_CANDIDATE"
    diagnostics = {
        "reasons": reasons,
        "site_spread": site_spread,
        "temporal_spread_hours": round(temporal_spread_h, 2),
        "mean_snr": round(mean_snr, 2) if mean_snr is not None else None,
        "mean_aci": round(mean_aci, 4) if mean_aci is not None else None,
        "mean_ndsi": round(mean_ndsi, 4) if mean_ndsi is not None else None,
        "static_bg_corr": round(mean_bg, 4) if mean_bg is not None else None,
    }
    return classification, diagnostics


def cluster_unfamiliar_observations(
    records: list[dict[str, Any]],
    embeddings: np.ndarray,
    min_cluster_size: int = 3,
    min_samples: int = 2,
    time_link_window_min: int = 30,
) -> dict[str, Any]:
    """
    Cluster unfamiliar/unlabelled embeddings using PCA-32 -> HDBSCAN (never UMAP-16!),
    project 2D scatter coordinates via UMAP-2D (PCA fallback), filter artefacts,
    and discover cross-modal site/time co-occurrences.
    """
    n = len(records)
    if n == 0 or embeddings.shape[0] == 0:
        return {
            "projection_method": "PCA_FALLBACK",
            "labels": np.zeros(0, dtype=int),
            "coords_2d": np.zeros((0, 2), dtype=np.float32),
            "clusters": [],
            "cross_modal_links": [],
            "silhouette": None,
        }

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    x_norm = (embeddings / norms).astype(np.float32)

    # Reduce to PCA(<=32) purely for density stability in HDBSCAN
    n_pca = min(32, n, x_norm.shape[1])
    if x_norm.shape[1] > 32 and n >= 4:
        cluster_feats = PCA(n_components=n_pca, random_state=42).fit_transform(x_norm).astype(np.float32)
        c_norms = np.linalg.norm(cluster_feats, axis=1, keepdims=True) + 1e-12
        cluster_feats = cluster_feats / c_norms
    else:
        cluster_feats = x_norm

    eff_min_size = max(2, min(min_cluster_size, max(2, n // 2)))
    labels = _run_hdbscan(cluster_feats, min_cluster_size=eff_min_size, min_samples=min(min_samples, eff_min_size))
    coords_2d, proj_method = project_2d_coords(x_norm)

    sil = None
    valid_mask = labels >= 0
    if int(np.sum(valid_mask)) >= 4 and len(set(labels[valid_mask].tolist())) >= 2:
        try:
            sil = round(float(silhouette_score(cluster_feats[valid_mask], labels[valid_mask])), 4)
        except Exception:
            sil = None

    clusters: list[dict[str, Any]] = []
    bio_idx = 1
    art_idx = 1
    raw_to_cluster_id: dict[int, str] = {}

    for raw_lbl in sorted(set(labels.tolist())):
        if raw_lbl < 0:
            continue
        member_indices = [i for i, l in enumerate(labels.tolist()) if l == raw_lbl]
        members = [records[i] for i in member_indices]
        classification, diag = evaluate_cluster_artefact_status(members)

        if classification == "BIOLOGICAL_CANDIDATE":
            c_code = f"U-{bio_idx:02d}"
            bio_idx += 1
        else:
            c_code = f"A-{art_idx:02d}"
            art_idx += 1

        c_id = f"CLU-{c_code}"
        raw_to_cluster_id[raw_lbl] = c_id

        mods = {str(m.get("modality_mode", "AUDIO_ONLY")) for m in members}
        if "MULTIMODAL" in mods or ("AUDIO_ONLY" in mods and "IMAGE_ONLY" in mods):
            mod_origin = "MULTIMODAL"
        elif "IMAGE_ONLY" in mods:
            mod_origin = "VISION"
        else:
            mod_origin = "AUDIO"

        anchors = [m.get("taxonomic_backoff_label") for m in members if m.get("taxonomic_backoff_label")]
        dom_anchor = max(set(anchors), key=anchors.count) if anchors else None
        dom_scores = [
            float(m["taxonomic_backoff_score"])
            for m in members
            if m.get("taxonomic_backoff_label") == dom_anchor and m.get("taxonomic_backoff_score") is not None
        ]
        dom_score = round(float(np.mean(dom_scores)), 4) if dom_scores else None
        priorities = [float(m.get("priority_score", 0.0)) for m in members]
        centroid_xy = np.mean(coords_2d[member_indices], axis=0)
        centroid_vec = np.mean(x_norm[member_indices], axis=0)

        clusters.append(
            {
                "cluster_id": c_id,
                "cluster_label": c_code,
                "modality_origin": mod_origin,
                "classification": classification,
                "member_count": len(members),
                "site_spread": diag["site_spread"],
                "dominant_taxonomic_anchor": dom_anchor,
                "dominant_anchor_score": dom_score,
                "cross_modal_linked": False,
                "linked_cluster_id": None,
                "mean_priority_score": round(float(np.mean(priorities)), 2),
                "mean_snr": diag["mean_snr"],
                "mean_aci": diag["mean_aci"],
                "mean_ndsi": diag["mean_ndsi"],
                "static_bg_corr": diag["static_bg_corr"],
                "temporal_spread_hours": diag["temporal_spread_hours"],
                "centroid_umap_x": round(float(centroid_xy[0]), 4),
                "centroid_umap_y": round(float(centroid_xy[1]), 4),
                "centroid_vec": centroid_vec,
                "artefact_diagnostics": diag,
                "summary_text": (
                    f"{classification}: {len(members)} observations across {diag['site_spread']} site(s)"
                    + (f", closest lineage: {dom_anchor}" if dom_anchor else "")
                ),
                "member_obs_ids": [str(m["obs_id"]) for m in members],
                "member_indices": member_indices,
            }
        )

    # Cross-modal site/time co-occurrence linking (±30 min, >= 2 co-occurrences)
    def _has_audio(m: dict[str, Any]) -> bool:
        return str(m.get("modality_mode", "")).upper() in ("AUDIO_ONLY", "MULTIMODAL")

    def _has_vision(m: dict[str, Any]) -> bool:
        return str(m.get("modality_mode", "")).upper() in ("IMAGE_ONLY", "MULTIMODAL")

    bio_clusters = [c for c in clusters if c["classification"] == "BIOLOGICAL_CANDIDATE"]
    audio_clusters = [
        c for c in bio_clusters
        if c["modality_origin"] == "AUDIO"
        or (c["modality_origin"] == "MULTIMODAL" and any(_has_audio(records[i]) for i in c["member_indices"]))
    ]
    vision_clusters = [
        c for c in bio_clusters
        if c["modality_origin"] == "VISION"
        or (c["modality_origin"] == "MULTIMODAL" and any(_has_vision(records[i]) for i in c["member_indices"]))
    ]
    cross_links: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for ac in audio_clusters:
        a_members = [records[i] for i in ac["member_indices"] if _has_audio(records[i])]
        for vc in vision_clusters:
            if ac["cluster_id"] == vc["cluster_id"]:
                continue
            pair_key = (min(ac["cluster_id"], vc["cluster_id"]), max(ac["cluster_id"], vc["cluster_id"]))
            if pair_key in seen_pairs:
                continue
            v_members = [records[i] for i in vc["member_indices"] if _has_vision(records[i])]
            shared_sites: set[str] = set()
            co_count = 0
            for am in a_members:
                am_dt = _safe_dt(am.get("captured_at"))
                if am_dt is None:
                    continue
                for vm in v_members:
                    if am.get("obs_id") == vm.get("obs_id"):
                        continue
                    if str(am.get("site_id")) != str(vm.get("site_id")):
                        continue
                    vm_dt = _safe_dt(vm.get("captured_at"))
                    if vm_dt is None:
                        continue
                    dt_min = abs((am_dt - vm_dt).total_seconds()) / 60.0
                    if dt_min <= float(time_link_window_min):
                        co_count += 1
                        shared_sites.add(str(am.get("site_id")))
            if co_count >= 2:
                seen_pairs.add(pair_key)
                conf = round(min(0.95, 0.45 + 0.15 * co_count + 0.10 * len(shared_sites)), 4)
                ac["cross_modal_linked"] = True
                ac["linked_cluster_id"] = vc["cluster_id"]
                vc["cross_modal_linked"] = True
                vc["linked_cluster_id"] = ac["cluster_id"]
                cross_links.append(
                    {
                        "link_id": f"LINK-{ac['cluster_label']}-{vc['cluster_label']}",
                        "audio_cluster_id": ac["cluster_id"],
                        "vision_cluster_id": vc["cluster_id"],
                        "shared_sites": sorted(shared_sites),
                        "co_occurrence_count": co_count,
                        "max_time_delta_min": float(time_link_window_min),
                        "link_confidence": conf,
                    }
                )

    obs_cluster_ids = [raw_to_cluster_id.get(int(l)) for l in labels.tolist()]
    return {
        "projection_method": proj_method,
        "labels": labels,
        "obs_cluster_ids": obs_cluster_ids,
        "coords_2d": coords_2d,
        "clusters": clusters,
        "cross_modal_links": cross_links,
        "silhouette": sil,
    }


def _safe_dt(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except Exception:
        return None

