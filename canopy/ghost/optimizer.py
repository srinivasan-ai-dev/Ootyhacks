"""Exact 0-1 Integer Linear Program (MILP) for 30-unit field-verification site selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp


def _reserve_cost(
    df: pd.DataFrame,
    picked_ids: set[Any],
    reg_counts: dict[str, int],
    regions: list[str],
    min_per_region: int,
    *,
    by_col: str = "site_id",
) -> int | None:
    """Minimum cost needed to satisfy remaining min_per_region quotas from unselected rows."""
    reserve = 0
    for r in regions:
        need = max(0, min_per_region - reg_counts[r])
        if need == 0:
            continue
        rem_costs = np.sort(
            df.loc[(df["region"] == r) & (~df[by_col].isin(picked_ids)), "audit_cost"].to_numpy(dtype=int)
        )
        if len(rem_costs) < need:
            return None
        reserve += int(np.sum(rem_costs[:need]))
    return reserve


def _greedy_baseline(df: pd.DataFrame, budget: int, min_per_region: int) -> dict[str, Any]:
    """Ratio greedy baseline respecting region minimums with remaining-quota budget reservation."""
    selected: set[str] = set()
    remaining = budget
    regions = sorted(df["region"].unique())
    reg_counts = {r: 0 for r in regions}

    # Satisfy minimum per region first, reserving budget for remaining unsatisfied regions
    for reg in regions:
        sub = df[df["region"] == reg].sort_values("voi_per_cost", ascending=False)
        for _, row in sub.iterrows():
            if reg_counts[reg] >= min_per_region:
                break
            sid = str(row["site_id"])
            c = int(row["audit_cost"])
            trial_picked = selected | {sid}
            trial_counts = dict(reg_counts)
            trial_counts[reg] += 1
            reserve = _reserve_cost(df, trial_picked, trial_counts, regions, min_per_region, by_col="site_id")
            if reserve is not None and c + reserve <= remaining:
                selected.add(sid)
                remaining -= c
                reg_counts[reg] += 1

    # Fill remaining budget by voi_per_cost
    rest = df[~df["site_id"].isin(selected)].sort_values("voi_per_cost", ascending=False)
    for _, row in rest.iterrows():
        c = int(row["audit_cost"])
        if c <= remaining:
            selected.add(str(row["site_id"]))
            remaining -= c

    sel_df = df[df["site_id"].isin(selected)]
    return {
        "total_voi": round(float(sel_df["voi_score"].sum()), 4),
        "total_cost": int(sel_df["audit_cost"].sum()),
        "sites_selected": len(sel_df),
    }


def _random_baseline(df: pd.DataFrame, budget: int, min_per_region: int, trials: int = 200) -> dict[str, Any]:
    """Average feasible random baseline over deterministic trials with quota budget reservation."""
    rng = np.random.default_rng(2026)
    regions = sorted(df["region"].unique())
    vois: list[float] = []
    for _ in range(trials):
        picked: set[int] = set()
        rem = budget
        reg_counts = {r: 0 for r in regions}
        for reg in regions:
            idxs = df.index[df["region"] == reg].to_numpy().copy()
            rng.shuffle(idxs)
            for idx in idxs:
                if reg_counts[reg] >= min_per_region:
                    break
                i_idx = int(idx)
                c = int(df.at[i_idx, "audit_cost"])
                trial_picked = picked | {i_idx}
                trial_counts = dict(reg_counts)
                trial_counts[reg] += 1
                reserve = _reserve_cost(
                    df, trial_picked, trial_counts, regions, min_per_region, by_col="_idx"
                )
                if reserve is not None and c + reserve <= rem:
                    picked.add(i_idx)
                    rem -= c
                    reg_counts[reg] += 1
        if not all(reg_counts[r] >= min_per_region for r in regions):
            continue
        rest = np.array([int(i) for i in df.index if int(i) not in picked], dtype=int)
        rng.shuffle(rest)
        for idx in rest:
            c = int(df.at[idx, "audit_cost"])
            if c <= rem:
                picked.add(int(idx))
                rem -= c
        if picked:
            vois.append(float(df.loc[sorted(picked), "voi_score"].sum()))
    return {
        "mean_voi": round(float(np.mean(vois)), 4) if vois else 0.0,
        "trials": trials,
        "feasible_trials": len(vois),
    }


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
    raw_w_sum = w_uncertainty + w_local_loss + w_bias_gap
    weights_warning: str | None = None
    if raw_w_sum <= 1e-9:
        wu = wl = wb = 1.0 / 3.0
        weights_warning = "All weights were zero; defaulted to equal weights."
    else:
        wu, wl, wb = w_uncertainty / raw_w_sum, w_local_loss / raw_w_sum, w_bias_gap / raw_w_sum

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

    # Explicit feasibility pre-check before calling MILP
    if budget < 0:
        raise ValueError(f"Budget must be non-negative (got {budget}).")
    if min_per_region < 0:
        raise ValueError(f"min_per_region must be non-negative (got {min_per_region}).")
    min_feasible_cost = 0
    region_min_breakdown: dict[str, int] = {}
    for reg in regions:
        reg_costs = np.sort(pool.loc[pool["region"] == reg, "audit_cost"].to_numpy(dtype=int))
        if len(reg_costs) < min_per_region:
            raise ValueError(
                f"Infeasible constraints: region {reg} has only {len(reg_costs)} candidate sites, "
                f"fewer than min_per_region={min_per_region}."
            )
        c_min = int(np.sum(reg_costs[:min_per_region]))
        region_min_breakdown[reg] = c_min
        min_feasible_cost += c_min
    if min_feasible_cost > budget:
        raise ValueError(
            f"Infeasible budget: budget={budget} is below minimum cost {min_feasible_cost} "
            f"required for min_per_region={min_per_region} ({region_min_breakdown})."
        )

    pool["_idx"] = pool.index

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
        "weights_warning": weights_warning,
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
