"""Forensic multi-source data cleaning & CAL/BLIND isolation for The Ghost Population."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from canopy.config import MIDNIGHT_DROP_DIR

DEFAULT_GHOST_DIR = MIDNIGHT_DROP_DIR / "ghost_population"


@dataclass
class GhostCleaningAudit:
    sites_raw: int
    sites_clean: int
    species_clean: int
    habitat_raw: int
    habitat_clean: int
    habitat_dups_removed: int
    habitat_case_fixed: int
    habitat_oob_clamped: int
    habitat_nulls_imputed: int
    surveys_raw: int
    surveys_clean: int
    surveys_dups_removed: int
    surveys_case_fixed: int
    surveys_dead_zero_effort: int
    surveys_effort_clamped: int
    surveys_oob_clamped: int
    surveys_nulls_imputed: int
    detector_raw: int
    detector_clean: int
    detector_dups_removed: int
    detector_case_fixed: int
    detector_bool_strings_fixed: int
    detector_percent_scores_fixed: int
    detector_scores_clamped: int
    detector_neg_events_clamped: int
    detector_missing_y_on_active: int
    unmatched_detector_keys: int
    raw_unmatched_detector_rows: int
    raw_unmatched_detector_keys: int
    cal_sites_count: int
    blind_sites_count: int
    ref_occupancy_rows: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_and_clean_ghost_data(data_dir: Path | None = None) -> dict[str, Any]:
    """
    Load and deterministically clean all 6 Ghost Population CSVs offline.
    Never modifies raw source files and strictly separates CAL vs BLIND site pools.
    """
    root = Path(data_dir) if data_dir is not None else DEFAULT_GHOST_DIR
    required = [
        "sites.csv",
        "species.csv",
        "habitat_by_wave.csv",
        "surveys.csv",
        "detector_outputs.csv",
        "reference_occupancy.csv",
    ]
    missing = [f for f in required if not (root / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing Ghost Population CSV(s) in {root}: {missing}")

    # 1. Sites & Species (reference metadata)
    sites_raw = pd.read_csv(root / "sites.csv")
    sites = sites_raw.copy()
    sites["site_id"] = sites["site_id"].astype(str).str.strip().str.upper()
    sites["region"] = sites["region"].astype(str).str.strip().str.upper()
    sites = sites.drop_duplicates(subset=["site_id"]).sort_values("site_id").reset_index(drop=True)

    species = pd.read_csv(root / "species.csv")
    species["species_id"] = species["species_id"].astype(str).str.strip().str.upper()
    species["guild"] = species["guild"].astype(str).str.strip().str.lower()
    species = species.drop_duplicates(subset=["species_id"]).sort_values("species_id").reset_index(drop=True)

    # 2. Reference Occupancy (CAL ground truth — strictly separated from BLIND!)
    ref = pd.read_csv(root / "reference_occupancy.csv")
    ref["site_id"] = ref["site_id"].astype(str).str.strip().str.upper()
    ref["species_id"] = ref["species_id"].astype(str).str.strip().str.upper()
    ref["wave"] = ref["wave"].astype(str).str.strip().str.upper()
    ref["occupied"] = pd.to_numeric(ref["occupied"], errors="coerce").astype(int)
    ref = ref.drop_duplicates(subset=["site_id", "species_id", "wave"]).reset_index(drop=True)

    cal_sites = set(ref["site_id"].unique())
    all_sites = set(sites["site_id"].unique())
    blind_sites = all_sites - cal_sites
    sites["split"] = np.where(sites["site_id"].isin(cal_sites), "CAL", "BLIND")

    # 3. Habitat by wave
    hab_raw = pd.read_csv(root / "habitat_by_wave.csv")
    hab = hab_raw.copy()
    hab_case_fixed = int(
        (hab["site_id"].astype(str) != hab["site_id"].astype(str).str.strip().str.upper()).sum()
        + (hab["wave"].astype(str) != hab["wave"].astype(str).str.strip().str.upper()).sum()
    )
    hab["site_id"] = hab["site_id"].astype(str).str.strip().str.upper()
    hab["wave"] = hab["wave"].astype(str).str.strip().str.upper()
    hab_dups = int(hab.duplicated(subset=["site_id", "wave"]).sum())
    hab_covs = ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]
    hab_oob = 0
    for c in hab_covs:
        num = pd.to_numeric(hab[c], errors="coerce")
        hab_oob += int(((num < 0.0) | (num > 1.0)).sum())
        hab[c] = num.clip(0.0, 1.0)
    # Count raw habitat nulls before duplicate collapsing
    hab_nulls = int(hab[hab_covs].isna().sum().sum())
    # Collapse duplicate keys using median across non-null entries
    hab = hab.groupby(["site_id", "wave"], as_index=False)[hab_covs].median()
    # Impute missing habitat values with same-site mean first, then CAL-only region-wave/global medians
    hab = hab.merge(
        sites[["site_id", "region", "split", "elevation_m", "initial_canopy", "initial_isolation"]],
        on="site_id",
        how="left",
    )
    hab["wave_num"] = hab["wave"].str[1:].astype(int)
    for c in hab_covs:
        hab[f"{c}_missing"] = hab[c].isna().astype(int)
        # Site interpolation first (strictly within same site, zero cross-site leak)
        hab[c] = hab[c].fillna(hab.groupby("site_id")[c].transform("mean"))
    cal_hab = hab[hab["split"] == "CAL"]
    rw_idx = pd.MultiIndex.from_frame(hab[["region", "wave"]])
    for c in hab_covs:
        # Region + wave median from CAL rows only
        rw_med = cal_hab.groupby(["region", "wave"])[c].median()
        rw_fill = pd.Series(rw_idx.map(rw_med), index=hab.index, dtype=float)
        hab[c] = hab[c].fillna(rw_fill)
        # Global fallback from CAL rows only
        hab[c] = hab[c].fillna(float(cal_hab[c].median()))
    hab = hab.sort_values(["site_id", "wave_num"]).reset_index(drop=True)

    # 4. Surveys
    surv_raw = pd.read_csv(root / "surveys.csv")
    raw_valid_survey_ids = set(surv_raw["survey_id"].astype(str).unique())
    surv = surv_raw.copy()
    surv_case_fixed = 0
    for col, mode in (
        ("survey_id", "upper"),
        ("site_id", "upper"),
        ("wave", "upper"),
        ("modality", "lower"),
        ("firmware", "upper"),
        ("time_of_day", "lower"),
    ):
        raw_s = surv[col].astype(str)
        norm_s = raw_s.str.strip().str.upper() if mode == "upper" else raw_s.str.strip().str.lower()
        surv_case_fixed += int((raw_s != norm_s).sum())
        surv[col] = norm_s

    surv_before = len(surv)
    surv = surv.drop_duplicates(subset=["survey_id"], keep="first").reset_index(drop=True)
    surv_dups = surv_before - len(surv)
    surv = surv.merge(sites[["site_id", "split"]], on="site_id", how="left")

    surv["scheduled_minutes"] = pd.to_numeric(surv["scheduled_minutes"], errors="coerce").fillna(60.0)
    act_raw = pd.to_numeric(surv["active_minutes"], errors="coerce")
    eff_clamped = int(((act_raw < 0.0) | (act_raw > surv["scheduled_minutes"])).sum())
    # Treat negative active_minutes (e.g. -5.0 sentinel) as missing so detector-active surveys can be recovered
    act_masked = act_raw.mask(act_raw < 0.0, np.nan)
    surv["active_minutes_missing"] = act_masked.isna().astype(int)
    surv["active_minutes"] = act_masked.clip(lower=0.0)
    surv["active_minutes"] = np.minimum(surv["active_minutes"], surv["scheduled_minutes"])
    # Remember: active_minutes == 0 is a DEAD sensor (no observation power, NOT a zero detection!)
    surv["is_dead_sensor"] = (surv["active_minutes"] == 0.0).astype(int)

    surv_covs = ["noise_index", "obstruction_index", "rain_index"]
    surv_oob = 0
    for c in surv_covs:
        num = pd.to_numeric(surv[c], errors="coerce")
        surv_oob += int(((num < 0.0) | (num > 1.0)).sum())
        surv[c] = num.clip(0.0, 1.0)
    surv_nulls = int(surv[surv_covs + ["active_minutes"]].isna().sum().sum())

    # Strict CAL-only covariate imputation (no BLIND transductive leakage)
    cal_surv = surv[surv["split"] == "CAL"]
    wm_idx = pd.MultiIndex.from_frame(surv[["wave", "modality"]])
    for c in surv_covs:
        surv[f"{c}_missing"] = surv[c].isna().astype(int)
        wm_med = cal_surv.groupby(["wave", "modality"])[c].median()
        wm_fill = pd.Series(wm_idx.map(wm_med), index=surv.index, dtype=float)
        surv[c] = surv[c].fillna(wm_fill).fillna(float(cal_surv[c].median()))

    # Keep track of active_minutes NaN safely (we will inspect detector y to know if sensor was active)
    surv["wave_num"] = surv["wave"].str[1:].astype(int)
    surv["effort_imputed_flag"] = surv["active_minutes"].isna().astype(int)
    surv = surv.sort_values(["site_id", "wave_num", "replicate"]).reset_index(drop=True)

    # 5. Detector Outputs
    det_raw = pd.read_csv(root / "detector_outputs.csv", low_memory=False)
    raw_det_sid = det_raw["survey_id"].astype(str)
    raw_unmatched_mask = ~raw_det_sid.isin(raw_valid_survey_ids)
    raw_unmatched_detector_rows = int(raw_unmatched_mask.sum())
    raw_unmatched_detector_keys = int(raw_det_sid[raw_unmatched_mask].nunique())
    det = det_raw.copy()
    det_case_fixed = int(
        (det["survey_id"].astype(str) != det["survey_id"].astype(str).str.strip().str.upper()).sum()
        + (det["species_id"].astype(str) != det["species_id"].astype(str).str.strip().str.upper()).sum()
    )
    det["survey_id"] = det["survey_id"].astype(str).str.strip().str.upper()
    det["species_id"] = det["species_id"].astype(str).str.strip().str.upper()

    det_before = len(det)
    det = det.drop_duplicates(subset=["survey_id", "species_id"], keep="first").reset_index(drop=True)
    det_dups = det_before - len(det)

    rep_s = det["reported_detection"].astype(str).str.strip().str.lower()
    bool_str_fixed = int(rep_s.isin(["true", "false"]).sum())
    rep_map = {"1": 1.0, "1.0": 1.0, "true": 1.0, "yes": 1.0, "0": 0.0, "0.0": 0.0, "false": 0.0, "no": 0.0}
    det["y"] = rep_s.map(rep_map)

    ms_s = det["model_score"].astype(str).str.strip()
    pct_mask = ms_s.str.endswith("%", na=False)
    pct_fixed = int(pct_mask.sum())
    ms_num = pd.to_numeric(ms_s.str.rstrip("%"), errors="coerce")
    ms_num.loc[pct_mask] = ms_num.loc[pct_mask] / 100.0
    scores_clamped = int(((ms_num < 0.0) | (ms_num > 1.0)).sum())
    det["score"] = ms_num.clip(0.0, 1.0)

    ev_num = pd.to_numeric(det["event_count"], errors="coerce")
    neg_ev_clamped = int((ev_num < 0.0).sum())
    det["event_count_clean"] = ev_num.clip(lower=0.0)

    # Check join completeness after canonicalization
    valid_survey_ids = set(surv["survey_id"].unique())
    unmatched = int((~det["survey_id"].isin(valid_survey_ids)).sum())

    # If active_minutes was NaN (or masked negative) but detector reported a valid y,
    # impute from CAL-only wave+modality active median (>0), falling back to CAL active global median
    surv_active_by_id = det.groupby("survey_id")["y"].apply(lambda s: s.notna().any())
    surv["has_detector_report"] = surv["survey_id"].map(surv_active_by_id).fillna(False)
    cal_active = surv[(surv["split"] == "CAL") & (surv["active_minutes"] > 0)]
    act_med = cal_active.groupby(["wave", "modality"])["active_minutes"].median()
    act_global_med = float(cal_active["active_minutes"].median())
    for idx in surv[surv["active_minutes"].isna()].index:
        if surv.at[idx, "has_detector_report"]:
            w, m = surv.at[idx, "wave"], surv.at[idx, "modality"]
            raw_fill = act_med.get((w, m))
            fill_val = act_global_med if raw_fill is None or pd.isna(raw_fill) else float(raw_fill)
            surv.at[idx, "active_minutes"] = min(fill_val, float(surv.at[idx, "scheduled_minutes"]))
        else:
            surv.at[idx, "active_minutes"] = 0.0
            surv.at[idx, "is_dead_sensor"] = 1

    # Merge active_minutes flag to count missing y on truly active sensors
    det_chk = det.merge(surv[["survey_id", "active_minutes"]], on="survey_id", how="left")
    missing_y_active = int(((det_chk["active_minutes"] > 0) & det_chk["y"].isna()).sum())

    audit = GhostCleaningAudit(
        sites_raw=len(sites_raw),
        sites_clean=len(sites),
        species_clean=len(species),
        habitat_raw=len(hab_raw),
        habitat_clean=len(hab),
        habitat_dups_removed=hab_dups,
        habitat_case_fixed=hab_case_fixed,
        habitat_oob_clamped=hab_oob,
        habitat_nulls_imputed=hab_nulls,
        surveys_raw=len(surv_raw),
        surveys_clean=len(surv),
        surveys_dups_removed=surv_dups,
        surveys_case_fixed=surv_case_fixed,
        surveys_dead_zero_effort=int((surv["is_dead_sensor"] == 1).sum()),
        surveys_effort_clamped=eff_clamped,
        surveys_oob_clamped=surv_oob,
        surveys_nulls_imputed=surv_nulls,
        detector_raw=len(det_raw),
        detector_clean=len(det),
        detector_dups_removed=det_dups,
        detector_case_fixed=det_case_fixed,
        detector_bool_strings_fixed=bool_str_fixed,
        detector_percent_scores_fixed=pct_fixed,
        detector_scores_clamped=scores_clamped,
        detector_neg_events_clamped=neg_ev_clamped,
        detector_missing_y_on_active=missing_y_active,
        unmatched_detector_keys=unmatched,
        raw_unmatched_detector_rows=raw_unmatched_detector_rows,
        raw_unmatched_detector_keys=raw_unmatched_detector_keys,
        cal_sites_count=len(cal_sites),
        blind_sites_count=len(blind_sites),
        ref_occupancy_rows=len(ref),
    )

    assert len(cal_sites & blind_sites) == 0, "CAL/BLIND contamination detected!"
    assert unmatched == 0, f"Unmatched detector survey_ids after cleaning: {unmatched}"

    return {
        "sites": sites,
        "species": species,
        "habitat": hab.drop(columns=["split"]),
        "surveys": surv.drop(columns=["split"]),
        "detector": det[["survey_id", "species_id", "y", "score", "event_count_clean"]].rename(
            columns={"event_count_clean": "event_count"}
        ),
        "reference": ref,
        "cal_sites": sorted(cal_sites),
        "blind_sites": sorted(blind_sites),
        "audit": audit.to_dict(),
    }
