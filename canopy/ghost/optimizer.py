"""Exact 0-1 Integer Linear Program (MILP) for 30-unit field-verification site selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp


def _greedy_baseline(df: pd.DataFrame, budget: int, min_per_region: int) -> dict[str, Any]:
    """Simple ratio greedy baseline respecting region minimums for benchmark comparison."""
    selected: list[str] = []
    remaining = budget
    regions = sorted(df["region"].unique())

    # Satisfy minimum per region first using cheapest high-efficiency sites
    for reg in regions:
        sub = df[df["region"] == reg].sort_values("voi_per_cost", ascending=False)
        cnt = 0
        for _, row in sub.iterrows():
            c = int(row["audit_cost"])
            if cnt < min_per_region and c <= remaining:
                selected.append(str(row["site_id"]))
                remaining -= c
                cnt += 1

    # Fill remaining budget by voi_per_cost
    rest = df[~df["site_id"].isin(selected)].sort_values("voi_per_cost", ascending=False)
    for _, row in rest.iterrows():
        c = int(row["audit_cost"])
        if c <= remaining:
            selected.append(str(row["site_id"]))
            remaining -= c

    sel_df = df[df["site_id"].isin(selected)]
    return {
        "total_voi": round(float(sel_df["voi_score"].sum()), 4),
        "total_cost": int(sel_df["audit_cost"].sum()),
        "sites_selected": len(sel_df),
    }


def _random_baseline(df: pd.DataFrame, budget: int, min_per_region: int, trials: int = 200) -> dict[str, Any]:
    """Average feasible random baseline over 200 deterministic trials."""
    rng = np.random.default_rng(2026)
    regions = sorted(df["region"].unique())
    vois: list[float] = []
    for _ in range(trials):
        picked: list[int] = []
        rem = budget
        for reg in regions:
            idxs = df.index[df["region"] == reg].to_numpy().copy()
            rng.shuffle(idxs)
            cnt = 0
            for idx in idxs:
                c = int(df.at[idx, "audit_cost"])
                if cnt < min_per_region and c <= rem:
                    picked.append(int(idx))
                    rem -= c
                    cnt += 1
        rest = np.array([i for i in df.index if i not in picked], dtype=int)
        rng.shuffle(rest)
        for idx in rest:
            c = int(df.at[idx, "audit_cost"])
            if c <= rem:
                picked.append(int(idx))
                rem -= c
        if picked:
            vois.append(float(df.loc[picked, "voi_score"].sum()))
    return {"mean_voi": round(float(np.mean(vois)), 4) if vois else 0.0, "trials": trials}


def optimize_verification_sites(
    site_wave_df: pd.DataFrame,
    sites_df: pd.DataFrame,
    species_df: pd.DataFrame,
    *,
    budget: int = 30,
    min_per_region: int = 2,
    w_uncertainty: float = 0.40,
    w_local_loss: float = 0.35,
    w_bias_gap: float = 0.25,
    blind_only: bool = True,
) -> dict[str, Any]:
    """
    Globally optimal budgeted field-verification selection via scipy.optimize.milp:
      maximize   sum_i x_i * VoI(i)
      subject to sum_i x_i * cost_i <= budget
                 sum_{i in r} x_i >= min_per_region   for each region r
                 x_i in {0, 1}
    """
    w_sum = max(w_uncertainty + w_local_loss + w_bias_gap, 1e-9)
    wu, wl, wb = w_uncertainty / w_sum, w_local_loss / w_sum, w_bias_gap / w_sum

    sp_w = dict(zip(species_df["species_id"], species_df["conservation_weight"]))
    w3 = site_wave_df[site_wave_df["wave"] == "W3"].copy()
    w3["cons_w"] = w3["species_id"].map(sp_w).fillna(1.0)
    w3["bernoulli_var"] = w3["p_occ_mean"] * (1.0 - w3["p_occ_mean"]) * 4.0  # scaled to [0..1]
    w3["bias_gap"] = np.abs(w3["naive_det"] - w3["p_occ_mean"])
    w3["loss_risk"] = w3["p_local_loss"].fillna(0.0)
    w3["row_voi"] = w3["cons_w"] * (wu * w3["bernoulli_var"] + wl * w3["loss_risk"] + wb * w3["bias_gap"])

    agg = w3.groupby("site_id", as_index=False).agg(
        voi_score=("row_voi", "sum"),
        uncertainty_component=("bernoulli_var", "mean"),
        loss_risk_component=("loss_risk", "mean"),
        bias_gap_component=("bias_gap", "mean"),
        mean_w3_occ=("p_occ_mean", "mean"),
        expected_local_losses=("loss_risk", "sum"),
    )

    pool = sites_df.merge(agg, on="site_id", how="inner")
    if blind_only and "split" in pool.columns:
        pool = pool[pool["split"] == "BLIND"].copy()
    pool = pool.sort_values("site_id").reset_index(drop=True)
    pool["voi_per_cost"] = pool["voi_score"] / np.maximum(pool["audit_cost"].astype(float), 1.0)

    n = len(pool)
    if n == 0:
        raise ValueError("No candidate sites available for MILP optimization.")

    costs = pool["audit_cost"].to_numpy(dtype=float)
    voi = pool["voi_score"].to_numpy(dtype=float)
    regions = sorted(pool["region"].unique())

    # Build linear constraints: row 0 = budget cap; rows 1..R = regional minimums
    rows_a = [costs]
    lb = [-np.inf]
    ub = [float(budget)]
    for reg in regions:
        mask = (pool["region"] == reg).to_numpy(dtype=float)
        rows_a.append(mask)
        lb.append(float(min_per_region))
        ub.append(np.inf)

    res = milp(
        c=-voi,  # scipy.milp minimizes c^T x
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(np.vstack(rows_a), lb, ub),
    )
    if not res.success or res.x is None:
        raise RuntimeError(f"MILP failed: {res.message}")

    x_bin = np.rint(res.x).astype(int)
    sel = pool[x_bin == 1].sort_values(["region", "voi_per_cost"], ascending=[True, False]).copy()

    region_counts = {reg: int((sel["region"] == reg).sum()) for reg in regions}
    total_cost = int(sel["audit_cost"].sum())
    assert total_cost <= budget, f"Budget violated: {total_cost} > {budget}"
    assert all(v >= min_per_region for v in region_counts.values()), f"Region min violated: {region_counts}"

    greedy = _greedy_baseline(pool, budget, min_per_region)
    rand_b = _random_baseline(pool, budget, min_per_region)
    opt_voi = round(float(sel["voi_score"].sum()), 4)

    return {
        "solver": "scipy.optimize.milp (Exact 0-1 ILP)",
        "pool_scope": "BLIND_ONLY" if blind_only else "ALL_SITES",
        "candidate_sites_count": n,
        "budget": int(budget),
        "min_per_region": int(min_per_region),
        "total_cost": total_cost,
        "budget_remaining": int(budget - total_cost),
        "sites_selected_count": int(len(sel)),
        "region_counts": region_counts,
        "constraints_verified": True,
        "weights": {"w_uncertainty": round(wu, 3), "w_local_loss": round(wl, 3), "w_bias_gap": round(wb, 3)},
        "total_voi": opt_voi,
        "expected_local_losses_covered": round(float(sel["expected_local_losses"].sum()), 3),
        "gain_vs_greedy_pct": round(((opt_voi - greedy["total_voi"]) / max(greedy["total_voi"], 1e-6)) * 100.0, 2),
        "gain_vs_random_pct": round(((opt_voi - rand_b["mean_voi"]) / max(rand_b["mean_voi"], 1e-6)) * 100.0, 2),
        "baselines": {"greedy": greedy, "random": rand_b},
        "selected_sites": [
            {
                "site_id": str(r["site_id"]),
                "region": str(r["region"]),
                "elevation_m": int(r["elevation_m"]),
                "audit_cost": int(r["audit_cost"]),
                "voi_score": round(float(r["voi_score"]), 4),
                "voi_per_cost": round(float(r["voi_per_cost"]), 4),
                "uncertainty_component": round(float(r["uncertainty_component"]), 4),
                "loss_risk_component": round(float(r["loss_risk_component"]), 4),
                "bias_gap_component": round(float(r["bias_gap_component"]), 4),
                "mean_w3_occ": round(float(r["mean_w3_occ"]), 4),
                "expected_local_losses": round(float(r["expected_local_losses"]), 3),
            }
            for _, r in sel.iterrows()
        ],
    }
