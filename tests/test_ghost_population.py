"""Automated tests for Mission 02 12th-Hour Bonus: The Ghost Population."""

from __future__ import annotations

from fastapi.testclient import TestClient

from canopy.api.main import app
from canopy.ghost.cleaner import load_and_clean_ghost_data
from canopy.ghost.occupancy import run_occupancy_analysis
from canopy.ghost.optimizer import optimize_verification_sites
from canopy.ghost.runner import run_ghost_population_pipeline


def test_ghost_cleaning_invariants_and_zero_leakage() -> None:
    cleaned = load_and_clean_ghost_data()
    aud = cleaned["audit"]
    assert aud["sites_clean"] == 120
    assert aud["cal_sites_count"] == 60
    assert aud["blind_sites_count"] == 60
    assert aud["habitat_clean"] == 480
    assert aud["surveys_clean"] == 5760
    assert aud["detector_clean"] == 57600
    assert aud["unmatched_detector_keys"] == 0
    assert aud["raw_unmatched_detector_rows"] > 0
    assert aud["raw_unmatched_detector_keys"] > 0
    assert aud["surveys_dead_zero_effort"] == 443
    assert aud["detector_percent_scores_fixed"] > 200
    assert aud["detector_bool_strings_fixed"] > 200
    assert set(cleaned["cal_sites"]).isdisjoint(set(cleaned["blind_sites"]))


def test_ghost_pipeline_cv_accuracy_and_milp_constraints() -> None:
    res = run_ghost_population_pipeline(budget=30, min_per_region=2, n_bootstrap=4, persist_outputs=False)
    cv = res["cv_metrics"]
    naive = cv["naive_ever_detected"]
    hmm = cv["dynamic_hmm_royle_link"]

    assert hmm["brier"] < 0.08
    assert hmm["brier"] < naive["brier"] * 0.35
    assert hmm["log_loss"] < naive["log_loss"] * 0.15
    assert hmm["roc_auc"] > 0.95
    assert hmm["local_loss_auc"] > 0.92
    assert hmm["species_wave_mae"] < naive["species_wave_mae"] * 0.25

    # Verify Firmware F2 false-positive surge detected on CAL
    assert res["firmware_shift"]["F2"]["fpr"] > res["firmware_shift"]["F1"]["fpr"] * 2.0

    # Verify exact 30-unit MILP constraints on BLIND sites only
    opt = res["optimization"]
    assert opt["pool_scope"] == "BLIND_ONLY"
    assert opt["total_cost"] <= 30
    assert opt["constraints_verified"] is True
    for reg in ("CENTRAL", "NORTH", "SOUTH"):
        assert opt["region_counts"][reg] >= 2

    # Ensure zero CAL sites selected
    cleaned = load_and_clean_ghost_data()
    selected_ids = {s["site_id"] for s in opt["selected_sites"]}
    assert selected_ids.isdisjoint(set(cleaned["cal_sites"]))

    # Probability coherence on ALL BLIND rows
    occ = run_occupancy_analysis(cleaned, n_bootstrap=4, n_folds=5)
    blind_rows = occ["site_wave_df"][occ["site_wave_df"]["split"] == "BLIND"]
    prob_sum = blind_rows["p_local_loss"] + blind_rows["p_local_gain"] + blind_rows["p_persist"]
    assert (prob_sum <= 1.0001).all(), f"Probability coherence violated: max={prob_sum.max()}"

    # Low budget baseline feasibility
    low_opt = optimize_verification_sites(
        occ["site_wave_df"],
        cleaned["sites"],
        cleaned["species"],
        budget=10,
        min_per_region=2,
        blind_only=True,
    )
    assert low_opt["baselines"]["random"]["feasible_trials"] > 0
    assert low_opt["total_cost"] <= 10

    # All-zero weights fallback guard
    zero_opt = optimize_verification_sites(
        occ["site_wave_df"],
        cleaned["sites"],
        cleaned["species"],
        budget=30,
        min_per_region=2,
        w_uncertainty=0.0,
        w_local_loss=0.0,
        w_bias_gap=0.0,
        blind_only=True,
    )
    assert zero_opt["weights_warning"] is not None
    assert zero_opt["sites_selected_count"] > 6
    assert abs(zero_opt["weights"]["w_uncertainty"] - 0.333) <= 0.01


def test_ghost_api_endpoints_offline() -> None:
    client = TestClient(app)
    r1 = client.get("/api/ghost/summary")
    assert r1.status_code == 200
    j1 = r1.json()
    assert "cv_metrics" in j1 and "optimization" in j1

    r2 = client.post(
        "/api/ghost/optimize",
        json={
            "budget": 24,
            "min_per_region": 2,
            "w_uncertainty": 0.6,
            "w_local_loss": 0.3,
            "w_bias_gap": 0.1,
            "blind_only": True,
        },
    )
    assert r2.status_code == 200
    j2 = r2.json()
    assert j2["total_cost"] <= 24
    assert all(v >= 2 for v in j2["region_counts"].values())
