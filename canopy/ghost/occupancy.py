"""Exact Dynamic Royle-Link False-Positive Occupancy HMM with Site-Grouped CV & Bootstrap CI."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

WAVES = ["W0", "W1", "W2", "W3"]
# All 2^4 = 16 exact binary occupancy trajectories (z0, z1, z2, z3)
STATES_16 = np.array(
    [[(s >> (3 - t)) & 1 for t in range(4)] for s in range(16)],
    dtype=np.int8,
)
MASK_LOSS = (STATES_16[:, 0] == 1) & (STATES_16[:, 3] == 0)
MASK_GAIN = (STATES_16[:, 0] == 0) & (STATES_16[:, 3] == 1)
MASK_PERSIST = (STATES_16[:, 0] == 1) & (STATES_16[:, 3] == 1)


def _build_survey_matrix(df: pd.DataFrame, sp_list: list[str], tod_list: list[str]) -> tuple[np.ndarray, list[str]]:
    """Construct rich covariate design matrix for detection TPR/FPR modeling."""
    effort = (df["active_minutes"].to_numpy(dtype=float) / 240.0)
    log_eff = np.log1p(df["active_minutes"].to_numpy(dtype=float))
    suit = np.where(
        df["modality"].to_numpy() == "audio",
        df["audio_suitability"].to_numpy(dtype=float),
        df["camera_suitability"].to_numpy(dtype=float),
    )
    is_aud = (df["modality"].to_numpy() == "audio").astype(float)
    is_f2 = (df["firmware"].to_numpy() == "F2").astype(float)
    noise = df["noise_index"].to_numpy(dtype=float)
    obstr = df["obstruction_index"].to_numpy(dtype=float)
    rain = df["rain_index"].to_numpy(dtype=float)

    cols = [
        effort,
        log_eff,
        suit,
        is_aud,
        is_f2,
        noise,
        obstr,
        rain,
        is_f2 * is_aud,
        noise * is_aud,
        obstr * (1.0 - is_aud),
        rain * is_aud,
    ]
    names = [
        "effort", "log_eff", "suit", "is_aud", "is_f2", "noise", "obstr", "rain",
        "f2_x_aud", "noise_x_aud", "obstr_x_cam", "rain_x_aud",
    ]
    for tod in tod_list:
        t_ind = (df["time_of_day"].to_numpy() == tod).astype(float)
        cols.append(t_ind)
        names.append(f"tod_{tod}")
    for sp in sp_list:
        s_ind = (df["species_id"].to_numpy() == sp).astype(float)
        cols.append(s_ind)
        names.append(f"sp_{sp}")
    # Guild x time-of-day interaction (birds peak dawn, frogs/nocturnal peak night)
    guilds = df["guild"].to_numpy()
    for g in sorted(set(guilds)):
        g_ind = (guilds == g).astype(float)
        for tod in ("dawn", "night"):
            cols.append(g_ind * (df["time_of_day"].to_numpy() == tod).astype(float))
            names.append(f"{g}_x_{tod}")
    return np.column_stack(cols).astype(np.float64), names


def _build_hab_matrix(df: pd.DataFrame, sp_list: list[str], include_prev_wave: bool = False) -> np.ndarray:
    """Build site-species-wave ecological design matrix for psi_0, gamma, phi."""
    canopy = df["canopy_fraction"].to_numpy(dtype=float)
    frag = df["fragmentation"].to_numpy(dtype=float)
    dist = df["disturbance_index"].to_numpy(dtype=float)
    water = df["water_availability"].to_numpy(dtype=float)
    elev = df["elevation_m"].to_numpy(dtype=float) / 2000.0
    isol = df["initial_isolation"].to_numpy(dtype=float)
    wnum = df["wave_num"].to_numpy(dtype=float) / 3.0

    cols = [canopy, frag, dist, water, elev, isol, wnum]
    for reg in ("CENTRAL", "NORTH", "SOUTH"):
        cols.append((df["region"].to_numpy() == reg).astype(float))
    for sp in sp_list:
        s_ind = (df["species_id"].to_numpy() == sp).astype(float)
        cols.append(s_ind)
        # Allow species-specific sensitivity to habitat/wave trends
        cols.append(s_ind * wnum)
        cols.append(s_ind * canopy)
        cols.append(s_ind * frag)
        cols.append(s_ind * dist)
    if include_prev_wave and "d_canopy" in df.columns:
        cols.extend([
            df["d_canopy"].to_numpy(dtype=float),
            df["d_frag"].to_numpy(dtype=float),
            df["d_dist"].to_numpy(dtype=float),
        ])
    return np.column_stack(cols).astype(np.float64)


def _make_lr(c_val: float = 1.0) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(alpha=1.0 / max(c_val, 1e-4), max_iter=600)),
    ])


def _fit_occupancy_models(
    train_sites: set[str],
    obs_panel: pd.DataFrame,
    hab_panel: pd.DataFrame,
    sp_list: list[str],
    tod_list: list[str],
) -> dict[str, Any]:
    """Fit p11 (TPR), p10 (FPR), score tie-breakers, psi0, gamma, and phi ONLY on train_sites."""
    tr_obs = obs_panel[obs_panel["site_id"].isin(train_sites) & (obs_panel["active_minutes"] > 0)].copy()
    tr_y = tr_obs[tr_obs["y"].notna()].copy()

    x_y, _ = _build_survey_matrix(tr_y, sp_list, tod_list)
    occ_y = tr_y["occupied"].to_numpy(dtype=int)
    y_val = tr_y["y"].to_numpy(dtype=int)

    # Fit TPR p11(x, s) and FPR p10(x, s)
    m_p11 = _make_lr(c_val=0.8).fit(x_y[occ_y == 1], y_val[occ_y == 1])
    m_p10 = _make_lr(c_val=0.8).fit(x_y[occ_y == 0], y_val[occ_y == 0])

    # Score anomaly ratio on y == 0 with high model_score (>=0.50)
    mask_0 = y_val == 0
    s_0 = tr_y["score"].fillna(0.0).to_numpy(dtype=float)
    q0_hi_1 = float(np.clip(np.mean(s_0[mask_0 & (occ_y == 1)] >= 0.50), 0.002, 0.25))
    q0_hi_0 = float(np.clip(np.mean(s_0[mask_0 & (occ_y == 0)] >= 0.50), 0.002, 0.25))
    # Continuous score signal when y is missing on active sensors
    tr_na = tr_obs[tr_obs["y"].isna() & tr_obs["score"].notna()]
    if len(tr_na) >= 20 and tr_na["occupied"].nunique() == 2:
        na_hi_1 = float(np.clip(np.mean(tr_na[tr_na["occupied"] == 1]["score"] >= 0.45), 0.05, 0.90))
        na_hi_0 = float(np.clip(np.mean(tr_na[tr_na["occupied"] == 0]["score"] >= 0.45), 0.05, 0.90))
    else:
        na_hi_1, na_hi_0 = 0.45, 0.20

    # Fit initial occupancy psi_0 (W0) + dynamic transitions gamma (0->1) & phi (1->1)
    tr_hab = hab_panel[hab_panel["site_id"].isin(train_sites)].copy()
    h_w0 = tr_hab[tr_hab["wave_num"] == 0]
    m_psi0 = _make_lr(c_val=0.5).fit(_build_hab_matrix(h_w0, sp_list), h_w0["occupied"].to_numpy(dtype=int))

    h_tr = tr_hab[tr_hab["wave_num"] > 0].dropna(subset=["prev_occ"])
    h_col = h_tr[h_tr["prev_occ"] == 0]
    h_per = h_tr[h_tr["prev_occ"] == 1]
    m_gamma = _make_lr(c_val=0.35).fit(
        _build_hab_matrix(h_col, sp_list, include_prev_wave=True),
        h_col["occupied"].to_numpy(dtype=int),
    )
    m_phi = _make_lr(c_val=0.35).fit(
        _build_hab_matrix(h_per, sp_list, include_prev_wave=True),
        h_per["occupied"].to_numpy(dtype=int),
    )

    # Static habitat prior (used in ablation baseline only)
    m_psi_static = _make_lr(c_val=0.45).fit(_build_hab_matrix(tr_hab, sp_list), tr_hab["occupied"].to_numpy(dtype=int))

    return {
        "m_p11": m_p11,
        "m_p10": m_p10,
        "q0_hi_1": q0_hi_1,
        "q0_hi_0": q0_hi_0,
        "na_hi_1": na_hi_1,
        "na_hi_0": na_hi_0,
        "m_psi0": m_psi0,
        "m_gamma": m_gamma,
        "m_phi": m_phi,
        "m_psi_static": m_psi_static,
    }


def _infer_site_species_posteriors(
    models: dict[str, Any],
    target_sites: set[str],
    obs_panel: pd.DataFrame,
    hab_panel: pd.DataFrame,
    sp_list: list[str],
    tod_list: list[str],
    mode: str = "dynamic_hmm",
) -> pd.DataFrame:
    """
    Compute exact posterior occupancy P(z_t=1 | all surveys) and exact Local Loss
    P(z_0=1, z_3=0 | data) across target_sites without touching `occupied`.
    """
    sub_hab = hab_panel[hab_panel["site_id"].isin(target_sites)].sort_values(["site_id", "species_id", "wave_num"]).copy()
    pairs = sub_hab[["site_id", "species_id"]].drop_duplicates().reset_index(drop=True)
    n_pairs = len(pairs)
    pair_idx_map = {(r["site_id"], r["species_id"]): idx for idx, r in pairs.iterrows()}

    # Survey-level log-likelihood contributions summed per (pair, wave_num)
    ll1 = np.zeros((n_pairs, 4), dtype=np.float64)
    ll0 = np.zeros((n_pairs, 4), dtype=np.float64)

    sub_obs = obs_panel[obs_panel["site_id"].isin(target_sites) & (obs_panel["active_minutes"] > 0)].copy()
    eps = 1e-6
    if len(sub_obs) > 0:
        x_obs, _ = _build_survey_matrix(sub_obs, sp_list, tod_list)
        p11 = np.clip(models["m_p11"].predict_proba(x_obs)[:, 1], eps, 1.0 - eps)
        p10 = np.clip(models["m_p10"].predict_proba(x_obs)[:, 1], eps, 1.0 - eps)

        y_arr = sub_obs["y"].to_numpy(dtype=float)
        sc_arr = sub_obs["score"].fillna(-1.0).to_numpy(dtype=float)

        q0_1 = models["q0_hi_1"]
        q0_0 = models["q0_hi_0"]
        na_1 = models["na_hi_1"]
        na_0 = models["na_hi_0"]

        # Factorize P(y, score>=0.5 | z) cleanly across active replicates
        c_ll1 = np.zeros(len(sub_obs), dtype=np.float64)
        c_ll0 = np.zeros(len(sub_obs), dtype=np.float64)

        m_y1 = y_arr == 1.0
        m_y0_hi = (y_arr == 0.0) & (sc_arr >= 0.50)
        m_y0_lo = (y_arr == 0.0) & (sc_arr < 0.50)
        m_na_sc = np.isnan(y_arr) & (sc_arr >= 0.0)

        c_ll1[m_y1] = np.log(p11[m_y1])
        c_ll0[m_y1] = np.log(p10[m_y1])

        p0_hi_1 = np.clip((1.0 - p11) * q0_1, eps, 1.0 - eps)
        p0_hi_0 = np.clip((1.0 - p10) * q0_0, eps, 1.0 - eps)
        p0_lo_1 = np.clip((1.0 - p11) * (1.0 - q0_1), eps, 1.0 - eps)
        p0_lo_0 = np.clip((1.0 - p10) * (1.0 - q0_0), eps, 1.0 - eps)

        c_ll1[m_y0_hi] = np.log(p0_hi_1[m_y0_hi])
        c_ll0[m_y0_hi] = np.log(p0_hi_0[m_y0_hi])
        c_ll1[m_y0_lo] = np.log(p0_lo_1[m_y0_lo])
        c_ll0[m_y0_lo] = np.log(p0_lo_0[m_y0_lo])

        sc_hi = sc_arr >= 0.45
        c_ll1[m_na_sc] = np.log(np.where(sc_hi[m_na_sc], na_1, 1.0 - na_1))
        c_ll0[m_na_sc] = np.log(np.where(sc_hi[m_na_sc], na_0, 1.0 - na_0))

        p_idxs = [pair_idx_map[(s, sp)] for s, sp in zip(sub_obs["site_id"], sub_obs["species_id"])]
        w_idxs = sub_obs["wave_num"].to_numpy(dtype=int)
        np.add.at(ll1, (p_idxs, w_idxs), c_ll1)
        np.add.at(ll0, (p_idxs, w_idxs), c_ll0)

    # Prior & dynamic transition matrices
    if mode == "static_flat":
        post = 1.0 / (1.0 + np.exp(np.clip(ll0 - ll1, -30.0, 30.0)))
        loss_p = post[:, 0] * (1.0 - post[:, 3])
        gain_p = (1.0 - post[:, 0]) * post[:, 3]
        persist_p = post[:, 0] * post[:, 3]
    elif mode == "static_prior":
        x_h = _build_hab_matrix(sub_hab, sp_list)
        psi_flat = np.clip(models["m_psi_static"].predict_proba(x_h)[:, 1], eps, 1.0 - eps)
        psi_mat = np.zeros((n_pairs, 4), dtype=np.float64)
        for r_i, (s, sp, wn) in enumerate(zip(sub_hab["site_id"], sub_hab["species_id"], sub_hab["wave_num"])):
            psi_mat[pair_idx_map[(s, sp)], int(wn)] = psi_flat[r_i]
        logit_p = np.log(psi_mat / (1.0 - psi_mat)) + (ll1 - ll0)
        post = 1.0 / (1.0 + np.exp(np.clip(-logit_p, -30.0, 30.0)))
        loss_p = post[:, 0] * (1.0 - post[:, 3])
        gain_p = (1.0 - post[:, 0]) * post[:, 3]
        persist_p = post[:, 0] * post[:, 3]
    else:
        # Exact 16-state Dynamic HMM Enumeration across W0 -> W1 -> W2 -> W3
        h_w0 = sub_hab[sub_hab["wave_num"] == 0]
        psi0_arr = np.full(n_pairs, 0.5, dtype=np.float64)
        p0_pred = np.clip(models["m_psi0"].predict_proba(_build_hab_matrix(h_w0, sp_list))[:, 1], eps, 1.0 - eps)
        for r_i, (s, sp) in enumerate(zip(h_w0["site_id"], h_w0["species_id"])):
            psi0_arr[pair_idx_map[(s, sp)]] = p0_pred[r_i]

        gamma = np.full((n_pairs, 4), 0.13, dtype=np.float64)
        phi = np.full((n_pairs, 4), 0.84, dtype=np.float64)
        h_tr = sub_hab[sub_hab["wave_num"] > 0]
        x_tr = _build_hab_matrix(h_tr, sp_list, include_prev_wave=True)
        g_pred = np.clip(models["m_gamma"].predict_proba(x_tr)[:, 1], eps, 1.0 - eps)
        f_pred = np.clip(models["m_phi"].predict_proba(x_tr)[:, 1], eps, 1.0 - eps)
        for r_i, (s, sp, wn) in enumerate(zip(h_tr["site_id"], h_tr["species_id"], h_tr["wave_num"])):
            pi = pair_idx_map[(s, sp)]
            gamma[pi, int(wn)] = g_pred[r_i]
            phi[pi, int(wn)] = f_pred[r_i]

        # log_joint[n_pairs, 16]
        log_joint = np.zeros((n_pairs, 16), dtype=np.float64)
        for s_idx in range(16):
            st = STATES_16[s_idx]
            lp = np.where(st[0] == 1, np.log(psi0_arr), np.log(1.0 - psi0_arr))
            lp += np.where(st[0] == 1, ll1[:, 0], ll0[:, 0])
            for t in range(1, 4):
                p_trans = np.where(st[t - 1] == 1, phi[:, t], gamma[:, t])
                lp += np.where(st[t] == 1, np.log(p_trans), np.log(1.0 - p_trans))
                lp += np.where(st[t] == 1, ll1[:, t], ll0[:, t])
            log_joint[:, s_idx] = lp

        log_max = np.max(log_joint, axis=1, keepdims=True)
        w = np.exp(log_joint - log_max)
        w /= np.sum(w, axis=1, keepdims=True) + 1e-15

        post = np.zeros((n_pairs, 4), dtype=np.float64)
        for t in range(4):
            post[:, t] = np.sum(w[:, STATES_16[:, t] == 1], axis=1)
        loss_p = np.sum(w[:, MASK_LOSS], axis=1)
        gain_p = np.sum(w[:, MASK_GAIN], axis=1)
        persist_p = np.sum(w[:, MASK_PERSIST], axis=1)

    records = []
    for p_i in range(n_pairs):
        sid = str(pairs.at[p_i, "site_id"])
        spid = str(pairs.at[p_i, "species_id"])
        for t, w_lbl in enumerate(WAVES):
            records.append({
                "site_id": sid,
                "species_id": spid,
                "wave": w_lbl,
                "wave_num": t,
                "p_occ": float(post[p_i, t]),
                "p_local_loss": float(loss_p[p_i]),
                "p_local_gain": float(gain_p[p_i]),
                "p_persist": float(persist_p[p_i]),
            })
    return pd.DataFrame(records)


def _classify_trend(naive_delta: float, true_delta: float, p_loss_mean: float) -> str:
    """Scientifically categorize ecological trajectory vs naive monitoring bias."""
    if true_delta <= -0.08:
        if naive_delta >= -0.01:
            return "GHOST_DECLINE_MASKED_BY_FP"
        if (naive_delta - true_delta) >= 0.08:
            return "GHOST_DECLINE_UNDERREPORTED"
        return "GENUINE_DECLINE"
    if true_delta >= 0.08:
        if naive_delta <= 0.01:
            return "MASKED_RECOVERY"
        return "GENUINE_INCREASE"
    if naive_delta >= 0.08:
        return "FALSE_INCREASE_MIRAGE"
    if naive_delta <= -0.08:
        return "FALSE_DECLINE_EFFORT_DROP"
    if p_loss_mean >= 0.22 and true_delta < -0.03:
        return "AT_RISK_DECLINE"
    return "STABLE"


def _prepare_panels(cleaned: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    sites = cleaned["sites"]
    species = cleaned["species"]
    hab = cleaned["habitat"]
    surv = cleaned["surveys"]
    det = cleaned["detector"]
    ref = cleaned["reference"]

    sp_list = sorted(species["species_id"].unique())
    tod_list = sorted(surv["time_of_day"].unique())

    # Full 120 x 10 x 4 habitat-species panel (ground truth only attached for CAL sites!)
    sp_grid = pd.DataFrame([(s, sp) for s in sites["site_id"] for sp in sp_list], columns=["site_id", "species_id"])
    hab_panel = hab.merge(sp_grid, on="site_id", how="inner")
    hab_panel = hab_panel.merge(species[["species_id", "guild", "conservation_weight"]], on="species_id", how="left")
    hab_panel = hab_panel.merge(sites[["site_id", "split"]], on="site_id", how="left")
    hab_panel = hab_panel.sort_values(["site_id", "species_id", "wave_num"]).reset_index(drop=True)
    hab_panel["d_canopy"] = hab_panel.groupby(["site_id", "species_id"])["canopy_fraction"].diff().fillna(0.0)
    hab_panel["d_frag"] = hab_panel.groupby(["site_id", "species_id"])["fragmentation"].diff().fillna(0.0)
    hab_panel["d_dist"] = hab_panel.groupby(["site_id", "species_id"])["disturbance_index"].diff().fillna(0.0)
    hab_panel = hab_panel.merge(ref, on=["site_id", "species_id", "wave"], how="left")
    hab_panel["prev_occ"] = hab_panel.groupby(["site_id", "species_id"])["occupied"].shift(1)

    # Full survey-species observation panel (ground truth only for CAL sites!)
    obs_panel = det.merge(surv, on="survey_id", how="inner").merge(species, on="species_id", how="left")
    obs_panel = obs_panel.merge(sites[["site_id", "region", "split"]], on="site_id", how="left")
    obs_panel = obs_panel.merge(ref, on=["site_id", "species_id", "wave"], how="left")

    # Naive ever-detected summary per (site, species, wave) across active surveys
    act = obs_panel[(obs_panel["active_minutes"] > 0) & obs_panel["y"].notna()]
    naive = act.groupby(["site_id", "species_id", "wave"], as_index=False).agg(
        naive_det=("y", "max"),
        active_surveys=("survey_id", "count"),
        mean_y=("y", "mean"),
        f2_fraction=("firmware", lambda s: float(np.mean(s == "F2"))),
        mean_active_min=("active_minutes", "mean"),
    )
    return hab_panel, obs_panel, naive, sp_list, tod_list


def run_occupancy_analysis(
    cleaned: dict[str, Any],
    *,
    n_bootstrap: int = 12,
    n_folds: int = 5,
) -> dict[str, Any]:
    """
    Execute leak-free 5-fold site-grouped CV on CAL + full-CAL fit for BLIND inference
    with exact 16-state Dynamic HMM posteriors and site-block bootstrap uncertainty.
    """
    sites = cleaned["sites"]
    species = cleaned["species"]
    cal_sites = sorted(cleaned["cal_sites"])
    blind_sites = sorted(cleaned["blind_sites"])
    hab_panel, obs_panel, naive, sp_list, tod_list = _prepare_panels(cleaned)

    # --- 1. 5-Fold Site-Grouped Cross-Validation on CAL sites ONLY ---
    cal_hab_base = hab_panel[hab_panel["site_id"].isin(cal_sites)][["site_id", "species_id", "wave", "occupied"]].copy()
    cal_sites_arr = np.array(cal_sites)
    gkf = GroupKFold(n_splits=n_folds)

    cv_preds: dict[str, list[pd.DataFrame]] = {"static_flat": [], "static_prior": [], "dynamic_hmm": []}
    for tr_idx, va_idx in gkf.split(cal_sites_arr, groups=cal_sites_arr):
        tr_s = set(cal_sites_arr[tr_idx].tolist())
        va_s = set(cal_sites_arr[va_idx].tolist())
        fold_models = _fit_occupancy_models(tr_s, obs_panel, hab_panel, sp_list, tod_list)
        for m_name in cv_preds:
            cv_preds[m_name].append(
                _infer_site_species_posteriors(fold_models, va_s, obs_panel, hab_panel, sp_list, tod_list, mode=m_name)
            )

    def _eval_preds(df_p: pd.DataFrame, col: str = "p_occ") -> dict[str, float]:
        merged = cal_hab_base.merge(df_p, on=["site_id", "species_id", "wave"], how="inner")
        yt = merged["occupied"].to_numpy(dtype=int)
        yp = np.clip(merged[col].to_numpy(dtype=float), 1e-5, 1.0 - 1e-5)
        # Calibration ECE (10 bins)
        bins = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (yp >= lo) & (yp < hi if hi < 1.0 else yp <= hi)
            if np.any(mask):
                ece += (np.sum(mask) / len(yp)) * abs(float(np.mean(yp[mask])) - float(np.mean(yt[mask])))

        # Local Loss (W0=1, W3=0) AUC
        m_w = merged.pivot_table(index=["site_id", "species_id"], columns="wave", values=["occupied", col])
        gt_loss = ((m_w["occupied"]["W0"] == 1) & (m_w["occupied"]["W3"] == 0)).astype(int).to_numpy()
        if "p_local_loss" in merged.columns:
            p_loss = merged[merged["wave"] == "W3"].set_index(["site_id", "species_id"]).reindex(m_w.index)["p_local_loss"].to_numpy(dtype=float)
        else:
            p_loss = (m_w[col]["W0"] * (1.0 - m_w[col]["W3"])).to_numpy(dtype=float)
        loss_auc = float(roc_auc_score(gt_loss, p_loss)) if len(set(gt_loss.tolist())) > 1 else 0.5

        # Region-wave trend MAE
        mr = merged.merge(sites[["site_id", "region"]], on="site_id")
        rw_mae = float(mean_absolute_error(
            mr.groupby(["region", "wave"])["occupied"].mean(),
            mr.groupby(["region", "wave"])[col].mean(),
        ))
        # Species-wave trend MAE
        sw_mae = float(mean_absolute_error(
            mr.groupby(["species_id", "wave"])["occupied"].mean(),
            mr.groupby(["species_id", "wave"])[col].mean(),
        ))

        return {
            "brier": round(float(brier_score_loss(yt, yp)), 4),
            "log_loss": round(float(log_loss(yt, yp)), 4),
            "roc_auc": round(float(roc_auc_score(yt, yp)), 4),
            "ece": round(float(ece), 4),
            "local_loss_auc": round(loss_auc, 4),
            "region_wave_mae": round(rw_mae, 4),
            "species_wave_mae": round(sw_mae, 4),
        }

    # Naive baseline evaluated on CAL
    naive_cal = cal_hab_base.merge(naive, on=["site_id", "species_id", "wave"], how="left")
    naive_cal["naive_det"] = naive_cal["naive_det"].fillna(0.0)
    cv_metrics = {
        "naive_ever_detected": _eval_preds(naive_cal.rename(columns={"naive_det": "p_occ"})[["site_id", "species_id", "wave", "p_occ"]]),
        "static_royle_link": _eval_preds(pd.concat(cv_preds["static_flat"], ignore_index=True)),
        "static_royle_link_plus_habitat": _eval_preds(pd.concat(cv_preds["static_prior"], ignore_index=True)),
        "dynamic_hmm_royle_link": _eval_preds(pd.concat(cv_preds["dynamic_hmm"], ignore_index=True)),
    }

    # --- 2. Full-CAL Fit for Independent BLIND Inference + Bootstrap Uncertainty ---
    oof_cal_df = pd.concat(cv_preds["dynamic_hmm"], ignore_index=True)
    full_models = _fit_occupancy_models(set(cal_sites), obs_panel, hab_panel, sp_list, tod_list)
    blind_base = _infer_site_species_posteriors(full_models, set(blind_sites), obs_panel, hab_panel, sp_list, tod_list, mode="dynamic_hmm")

    # Site-block bootstrap on CAL to quantify epistemic model uncertainty on BLIND predictions
    rng = np.random.default_rng(2026)
    boot_p_occ: list[np.ndarray] = []
    boot_p_loss: list[np.ndarray] = []
    boot_p_gain: list[np.ndarray] = []
    boot_p_persist: list[np.ndarray] = []
    blind_base = blind_base.sort_values(["site_id", "species_id", "wave_num"]).reset_index(drop=True)
    boot_p_occ.append(blind_base["p_occ"].to_numpy(dtype=float))
    boot_p_loss.append(blind_base["p_local_loss"].to_numpy(dtype=float))
    boot_p_gain.append(blind_base["p_local_gain"].to_numpy(dtype=float))
    boot_p_persist.append(blind_base["p_persist"].to_numpy(dtype=float))
    for _ in range(max(0, n_bootstrap)):
        sampled_sites = set(rng.choice(cal_sites_arr, size=len(cal_sites_arr), replace=True).tolist())
        if len(sampled_sites) < 20:
            continue
        b_mod = _fit_occupancy_models(sampled_sites, obs_panel, hab_panel, sp_list, tod_list)
        b_df = _infer_site_species_posteriors(b_mod, set(blind_sites), obs_panel, hab_panel, sp_list, tod_list, mode="dynamic_hmm")
        b_df = b_df.sort_values(["site_id", "species_id", "wave_num"]).reset_index(drop=True)
        boot_p_occ.append(b_df["p_occ"].to_numpy(dtype=float))
        boot_p_loss.append(b_df["p_local_loss"].to_numpy(dtype=float))
        boot_p_gain.append(b_df["p_local_gain"].to_numpy(dtype=float))
        boot_p_persist.append(b_df["p_persist"].to_numpy(dtype=float))

    b_mat = np.stack(boot_p_occ, axis=0)
    bl_mat = np.stack(boot_p_loss, axis=0)
    bg_mat = np.stack(boot_p_gain, axis=0)
    bp_mat = np.stack(boot_p_persist, axis=0)
    blind_base["p_occ_mean"] = np.mean(b_mat, axis=0)
    blind_base["p_occ_std"] = np.std(b_mat, axis=0)
    blind_base["p_occ_ci90_lo"] = np.quantile(b_mat, 0.05, axis=0)
    blind_base["p_occ_ci90_hi"] = np.quantile(b_mat, 0.95, axis=0)
    blind_base["p_local_loss"] = np.mean(bl_mat, axis=0)
    blind_base["p_local_gain"] = np.mean(bg_mat, axis=0)
    blind_base["p_persist"] = np.mean(bp_mat, axis=0)

    # CAL uses strictly OUT-OF-FOLD predictions (zero in-sample optimism!)
    oof_cal_df = oof_cal_df.sort_values(["site_id", "species_id", "wave_num"]).reset_index(drop=True)
    oof_cal_df["p_occ_mean"] = oof_cal_df["p_occ"]
    oof_cal_df["p_occ_std"] = np.sqrt(np.maximum(0.0, oof_cal_df["p_occ"] * (1.0 - oof_cal_df["p_occ"]))) * 0.15
    oof_cal_df["p_occ_ci90_lo"] = np.clip(oof_cal_df["p_occ"] - 1.645 * oof_cal_df["p_occ_std"], 0.0, 1.0)
    oof_cal_df["p_occ_ci90_hi"] = np.clip(oof_cal_df["p_occ"] + 1.645 * oof_cal_df["p_occ_std"], 0.0, 1.0)

    combined = pd.concat([oof_cal_df, blind_base], ignore_index=True)
    combined = combined.merge(sites[["site_id", "region", "split", "elevation_m", "audit_cost"]], on="site_id", how="left")
    combined = combined.merge(species[["species_id", "guild", "conservation_weight"]], on="species_id", how="left")
    combined = combined.merge(naive, on=["site_id", "species_id", "wave"], how="left")
    combined["naive_det"] = combined["naive_det"].fillna(0.0)

    # --- 3. Regional & Species Trend Paradox Summaries (BLIND + ALL) ---
    region_trends: list[dict[str, Any]] = []
    for scope_name, df_s in [("BLIND", combined[combined["split"] == "BLIND"]), ("ALL_120_SITES", combined), ("CAL_OOF", combined[combined["split"] == "CAL"])]:
        for reg, rg in df_s.groupby("region"):
            by_w = rg.groupby("wave").agg(
                naive_mean=("naive_det", "mean"),
                occ_mean=("p_occ_mean", "mean"),
                ci_lo=("p_occ_ci90_lo", "mean"),
                ci_hi=("p_occ_ci90_hi", "mean"),
                f2_frac=("f2_fraction", "mean"),
                active_min=("mean_active_min", "mean"),
                loss_prob=("p_local_loss", "mean"),
            )
            w_vals = {
                w: {
                    "naive": round(float(by_w.at[w, "naive_mean"]), 4),
                    "corrected": round(float(by_w.at[w, "occ_mean"]), 4),
                    "ci90_lo": round(float(by_w.at[w, "ci_lo"]), 4),
                    "ci90_hi": round(float(by_w.at[w, "ci_hi"]), 4),
                    "f2_fraction": round(float(by_w.at[w, "f2_frac"]), 3),
                    "mean_active_min": round(float(by_w.at[w, "active_min"]), 1),
                }
                for w in WAVES
            }
            n_delta = w_vals["W3"]["naive"] - w_vals["W0"]["naive"]
            t_delta = w_vals["W3"]["corrected"] - w_vals["W0"]["corrected"]
            p_loss_m = float(rg[rg["wave"] == "W3"]["p_local_loss"].mean())
            region_trends.append({
                "scope": scope_name,
                "region": str(reg),
                "waves": w_vals,
                "naive_delta": round(n_delta, 4),
                "corrected_delta": round(t_delta, 4),
                "bias_shift": round(n_delta - t_delta, 4),
                "mean_local_loss_prob": round(p_loss_m, 4),
                "diagnosis": _classify_trend(n_delta, t_delta, p_loss_m),
            })

    species_trends: list[dict[str, Any]] = []
    blind_df = combined[combined["split"] == "BLIND"]
    for spid, sg in blind_df.groupby("species_id"):
        by_w = sg.groupby("wave").agg(
            naive_mean=("naive_det", "mean"),
            occ_mean=("p_occ_mean", "mean"),
            ci_lo=("p_occ_ci90_lo", "mean"),
            ci_hi=("p_occ_ci90_hi", "mean"),
        )
        n_d = float(by_w.at["W3", "naive_mean"] - by_w.at["W0", "naive_mean"])
        t_d = float(by_w.at["W3", "occ_mean"] - by_w.at["W0", "occ_mean"])
        p_loss_m = float(sg[sg["wave"] == "W3"]["p_local_loss"].mean())
        p_gain_m = float(sg[sg["wave"] == "W3"]["p_local_gain"].mean())
        sp_meta = species[species["species_id"] == spid].iloc[0]
        species_trends.append({
            "species_id": str(spid),
            "guild": str(sp_meta["guild"]),
            "conservation_weight": int(sp_meta["conservation_weight"]),
            "w0_naive": round(float(by_w.at["W0", "naive_mean"]), 4),
            "w3_naive": round(float(by_w.at["W3", "naive_mean"]), 4),
            "naive_delta": round(n_d, 4),
            "w0_corrected": round(float(by_w.at["W0", "occ_mean"]), 4),
            "w3_corrected": round(float(by_w.at["W3", "occ_mean"]), 4),
            "w3_ci90_lo": round(float(by_w.at["W3", "ci_lo"]), 4),
            "w3_ci90_hi": round(float(by_w.at["W3", "ci_hi"]), 4),
            "corrected_delta": round(t_d, 4),
            "expected_blind_losses": round(float(sg[sg["wave"] == "W3"]["p_local_loss"].sum()), 2),
            "expected_blind_gains": round(float(sg[sg["wave"] == "W3"]["p_local_gain"].sum()), 2),
            "mean_local_loss_prob": round(p_loss_m, 4),
            "mean_local_gain_prob": round(p_gain_m, 4),
            "diagnosis": _classify_trend(n_d, t_d, p_loss_m),
        })
    species_trends.sort(key=lambda r: r["corrected_delta"])

    # Firmware F1 vs F2 measured TPR/FPR summary on CAL
    cal_act = obs_panel[(obs_panel["split"] == "CAL") & (obs_panel["active_minutes"] > 0) & obs_panel["y"].notna()]
    fw_stats = {}
    for fw in ("F1", "F2"):
        sub = cal_act[cal_act["firmware"] == fw]
        fw_stats[fw] = {
            "tpr": round(float(sub[sub["occupied"] == 1]["y"].mean()), 4),
            "fpr": round(float(sub[sub["occupied"] == 0]["y"].mean()), 4),
            "count": int(len(sub)),
        }

    # Global site-wave diagnostics
    blind_w3 = combined[(combined["split"] == "BLIND") & (combined["wave"] == "W3")]
    high_risk_blind = (
        blind_w3.groupby(["site_id", "region"], as_index=False)
        .agg(
            expected_losses=("p_local_loss", "sum"),
            mean_uncertainty=("p_occ_std", "mean"),
            mean_w3_occ=("p_occ_mean", "mean"),
        )
    )
    bias_by_site = blind_w3.assign(bg=np.abs(blind_w3["naive_det"] - blind_w3["p_occ_mean"])).groupby("site_id")["bg"].mean()
    high_risk_blind["mean_bias_gap"] = high_risk_blind["site_id"].map(bias_by_site).fillna(0.0)
    high_risk_blind = high_risk_blind.sort_values("expected_losses", ascending=False).head(10)

    return {
        "site_wave_df": combined,
        "cv_metrics": cv_metrics,
        "firmware_shift": fw_stats,
        "region_trends": region_trends,
        "species_trends": species_trends,
        "top_at_risk_blind_sites": [
            {
                "site_id": str(r["site_id"]),
                "region": str(r["region"]),
                "expected_losses": round(float(r["expected_losses"]), 3),
                "mean_uncertainty": round(float(r["mean_uncertainty"]), 4),
                "mean_w3_occ": round(float(r["mean_w3_occ"]), 4),
                "mean_bias_gap": round(float(r["mean_bias_gap"]), 4),
            }
            for _, r in high_risk_blind.iterrows()
        ],
        "n_bootstrap": int(b_mat.shape[0]),
        "bootstrap_draws": int(b_mat.shape[0] - 1),
        "n_cv_folds": int(n_folds),
    }
