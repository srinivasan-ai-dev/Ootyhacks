"""Tests for FastAPI endpoints, 4-mode drop evaluation, question solver & zero-train freeze."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from canopy.api.main import app
from canopy.config import CONFIG
from canopy.db import close_thread_connections, init_db
from canopy.ingest.dataset_fetcher import seed_sites_and_species_catalog
from canopy.pipeline import ensure_default_taxonomic_anchors


def _get_client() -> TestClient:
    init_db()
    seed_sites_and_species_catalog()
    ensure_default_taxonomic_anchors()
    return TestClient(app)


def test_health_and_mission_question_solver_and_drop_freeze() -> None:
    client = _get_client()
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "OK"

    # Question solving with numeric telemetry (offline deterministic fallback)
    q_resp = client.post(
        "/api/mission/solve",
        json={
            "question_text": "At 2150m in Shola Grassland, sensor shows S_max=0.83 and P_e=0.08 < 0.30. Classify.",
            "allow_online_adaption_reasoning": False,
        },
    )
    assert q_resp.status_code == 200
    q_data = q_resp.json()
    assert q_data["frozen_weights_verified"] is True
    assert "KNOWN_WITH_ECOLOGICAL_ANOMALY" in q_data["answer_summary"]

    # Zero-train evaluation drop invariance check across tabular + question items
    pre_checksum = CONFIG.state_checksum()
    drop_resp = client.post(
        "/api/evaluate_drop",
        json={
            "drop_name": "pytest_drop",
            "input_mode": "MIXED_DROP",
            "rows": [
                {"obs_id": "DROP-TAB-1", "site_id": "NILGIRI_S01", "elevation_m": 2200, "snr_db": 14.0, "ndsi": 0.45, "aci": 0.55, "s_max": 0.35, "ood_distance": 3.4}
            ],
            "questions": [
                {"id": "Q1", "question": "Sensor reports NDSI=-0.65 and SNR=-2.0 dB. Gate classification?"}
            ],
            "persist_to_db": False,
            "run_discovery_clustering": False,
        },
    )
    assert drop_resp.status_code == 200
    d_json = drop_resp.json()
    assert d_json["frozen_weights_verified"] is True
    assert d_json["items_processed"] == 2
    assert d_json["model_state_checksum"] == pre_checksum
    assert d_json["results"][0]["gate_status"] == "UNFAMILIAR_BIOLOGICAL"
    assert d_json["results"][1]["gate_status"] == "NOISE_ARTEFACT"

    # Multipart /api/analyze + /api/admin/register_prototype
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, 0.5 * np.sin(2 * np.pi * 2400 * t), sr, format="WAV")
    buf.seek(0)
    a_resp = client.post(
        "/api/analyze",
        files={"audio": ("test.wav", buf.read(), "audio/wav")},
        data={"metadata_json": '{"site_id": "NILGIRI_S02", "elevation_m": 2080}'},
    )
    assert a_resp.status_code == 200
    assert a_resp.json()["modality_mode"] == "AUDIO_ONLY"

    hot_resp = client.post(
        "/api/admin/register_prototype",
        json={
            "taxon_id": "SP_HOTSWAP_TEST",
            "scientific_name": "Glaucidium radiatum",
            "common_name": "Jungle Owlet",
            "taxonomic_order": "Strigiformes",
            "taxonomic_family": "Strigidae",
            "taxonomic_genus": "Glaucidium",
            "diel_pattern": "NOCTURNAL",
        },
    )
    assert hot_resp.status_code == 200
    assert hot_resp.json()["taxon_id"] == "SP_HOTSWAP_TEST"
    close_thread_connections()

