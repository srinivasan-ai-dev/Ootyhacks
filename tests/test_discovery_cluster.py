"""Tests for Section 4D & 4F: HDBSCAN discovery, artefact filter, cross-modal links & priority."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import normalized_mutual_info_score

from canopy.discovery.clusterer import cluster_unfamiliar_observations
from canopy.discovery.priority import compute_priority_score
from canopy.discovery.ssl_adapter import SSLDomainAdapter


def test_cluster_recovery_artefact_filter_and_cross_modal_link() -> None:
    rng = np.random.default_rng(123)
    # 3 distinct clusters: C0 = Audio Bio, C1 = Vision Bio (co-occurs at NILGIRI_S02 within 10min), C2 = Stationary Hum Artefact
    c0 = rng.normal(loc=[3.0, 0.0, 0.0] + [0.0] * 61, scale=0.08, size=(6, 64)).astype(np.float32)
    c1 = rng.normal(loc=[0.0, 3.0, 0.0] + [0.0] * 61, scale=0.08, size=(6, 64)).astype(np.float32)
    c2 = rng.normal(loc=[0.0, 0.0, 3.0] + [0.0] * 61, scale=0.05, size=(6, 64)).astype(np.float32)
    mat = np.vstack([c0, c1, c2])
    gt = [0] * 6 + [1] * 6 + [2] * 6

    records = []
    for i in range(6):
        records.append({
            "obs_id": f"A-{i}", "site_id": "NILGIRI_S02" if i < 4 else "NILGIRI_S01",
            "captured_at": f"2026-12-19T21:{10 + i*2:02d}:00Z", "modality_mode": "AUDIO_ONLY",
            "snr_db": 18.0, "aci_norm": 0.65, "ndsi": 0.55, "tonality": 0.80, "yamnet_bio_prob": 0.82,
            "taxonomic_backoff_label": "Rhacophoridae", "taxonomic_backoff_score": 0.78, "priority_score": 88.0,
        })
    for i in range(6):
        records.append({
            "obs_id": f"V-{i}", "site_id": "NILGIRI_S02" if i < 4 else "NILGIRI_S03",
            "captured_at": f"2026-12-19T21:{15 + i*2:02d}:00Z", "modality_mode": "IMAGE_ONLY",
            "roi_conf": 0.85, "taxonomic_backoff_label": "Rhacophoridae", "taxonomic_backoff_score": 0.81, "priority_score": 85.0,
        })
    for i in range(6):
        records.append({
            "obs_id": f"HUM-{i}", "site_id": "NILGIRI_S05",
            "captured_at": f"2026-12-19T03:{10 + i:02d}:00Z", "modality_mode": "AUDIO_ONLY",
            "snr_db": 12.0, "aci_norm": 0.04, "ndsi": -0.45, "tonality": 0.90, "peak_freq_hz": 500.0, "yamnet_bio_prob": 0.08,
            "priority_score": 15.0,
        })

    res = cluster_unfamiliar_observations(records, mat, min_cluster_size=3, min_samples=2, time_link_window_min=30)
    assert normalized_mutual_info_score(gt, res["labels"]) >= 0.85
    classes = {c["classification"] for c in res["clusters"]}
    assert "BIOLOGICAL_CANDIDATE" in classes
    assert "ENV_ARTEFACT" in classes
    assert len(res["cross_modal_links"]) >= 1


def test_ssl_adapter_cpu_and_priority_ranking() -> None:
    rng = np.random.default_rng(7)
    embs = rng.normal(size=(16, 128)).astype(np.float32)
    adapter = SSLDomainAdapter(in_dim=128, out_dim=64)
    fit_res = adapter.fit_unlabelled(embs, epochs=3)
    assert fit_res["trained"] is True
    out = adapter.transform(embs)
    assert out.shape == (16, 64)

    p_novel, _ = compute_priority_score("UNFAMILIAR_BIOLOGICAL", "NONE", 3.5, 2.4, 0.90, 0.20, False, cluster_member_count=5, conservation_status="EN")
    p_known, _ = compute_priority_score("KNOWN_SPECIES", "NONE", 0.9, 2.4, 0.90, 0.95, False, cluster_member_count=1, conservation_status="LC")
    p_noise, _ = compute_priority_score("NOISE_ARTEFACT", "NONE", 4.0, 2.4, 0.05, 0.50, True)
    assert 0.0 <= p_noise < p_known < p_novel <= 100.0

