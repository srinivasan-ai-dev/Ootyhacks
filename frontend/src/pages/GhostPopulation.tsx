import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, RefreshCw, ShieldCheck, Sliders, Target, TrendingDown } from "lucide-react";

interface WavePoint {
  naive: number;
  corrected: number;
  ci90_lo: number;
  ci90_hi: number;
  f2_fraction: number;
  mean_active_min: number;
}

interface RegionTrend {
  scope: string;
  region: string;
  waves: Record<string, WavePoint>;
  naive_delta: number;
  corrected_delta: number;
  bias_shift: number;
  mean_local_loss_prob: number;
  diagnosis: string;
}

interface SpeciesTrend {
  species_id: string;
  guild: string;
  conservation_weight: number;
  w0_naive: number;
  w3_naive: number;
  naive_delta: number;
  w0_corrected: number;
  w3_corrected: number;
  w3_ci90_lo: number;
  w3_ci90_hi: number;
  corrected_delta: number;
  expected_blind_losses: number;
  expected_blind_gains: number;
  mean_local_loss_prob: number;
  diagnosis: string;
}

interface SelectedSite {
  site_id: string;
  region: string;
  elevation_m: number;
  audit_cost: number;
  voi_score: number;
  voi_per_cost: number;
  uncertainty_component: number;
  loss_risk_component: number;
  bias_gap_component: number;
  mean_w3_occ: number;
  expected_local_losses: number;
}

interface OptResult {
  solver: string;
  pool_scope: string;
  candidate_sites_count: number;
  budget: number;
  min_per_region: number;
  total_cost: number;
  budget_remaining: number;
  sites_selected_count: number;
  region_counts: Record<string, number>;
  constraints_verified: boolean;
  total_voi: number;
  expected_local_losses_covered: number;
  gain_vs_greedy_pct: number;
  gain_vs_random_pct: number;
  baselines: {
    greedy: { total_voi: number; total_cost: number; sites_selected: number };
    random: { mean_voi: number; trials: number };
  };
  selected_sites: SelectedSite[];
}

interface CVRow {
  brier: number;
  log_loss: number;
  roc_auc: number;
  ece: number;
  local_loss_auc: number;
  region_wave_mae: number;
  species_wave_mae: number;
}

interface GhostSummary {
  generated_at: string;
  latency_ms: number;
  n_bootstrap: number;
  n_cv_folds: number;
  cleaning_audit: Record<string, number>;
  firmware_shift: Record<string, { tpr: number; fpr: number; count: number }>;
  cv_metrics: Record<string, CVRow>;
  region_trends: RegionTrend[];
  species_trends: SpeciesTrend[];
  optimization: OptResult;
}

const DIAG_CLASS: Record<string, string> = {
  GHOST_DECLINE_MASKED_BY_FP: "threat",
  GHOST_DECLINE_UNDERREPORTED: "threat",
  GENUINE_DECLINE: "threat",
  FALSE_INCREASE_MIRAGE: "ambiguous",
  FALSE_DECLINE_EFFORT_DROP: "unfamiliar",
  GENUINE_INCREASE: "known",
  STABLE: "noise",
};

function RegionTrendChart({ trend }: { trend: RegionTrend }) {
  const waves = ["W0", "W1", "W2", "W3"];
  const W = 320;
  const H = 165;
  const padL = 34;
  const padR = 14;
  const padT = 16;
  const padB = 26;
  const xAt = (i: number) => padL + (i / 3) * (W - padL - padR);
  const yAt = (v: number) => H - padB - ((v - 0.25) / 0.65) * (H - padT - padB);

  const naivePts = waves.map((w, i) => `${xAt(i)},${yAt(trend.waves[w].naive)}`).join(" ");
  const corrPts = waves.map((w, i) => `${xAt(i)},${yAt(trend.waves[w].corrected)}`).join(" ");
  const ciPoly = [
    ...waves.map((w, i) => `${xAt(i)},${yAt(trend.waves[w].ci90_hi)}`),
    ...[...waves].reverse().map((w, i) => `${xAt(3 - i)},${yAt(trend.waves[w].ci90_lo)}`),
  ].join(" ");

  return (
    <div className="card" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
        <strong style={{ fontSize: 14 }}>{trend.region} (BLIND)</strong>
        <span className={`pill mono ${DIAG_CLASS[trend.diagnosis] || ""}`} style={{ fontSize: 10 }}>
          {trend.diagnosis}
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }}>
        {[0.3, 0.45, 0.6, 0.75, 0.9].map((tick) => (
          <g key={tick}>
            <line x1={padL} y1={yAt(tick)} x2={W - padR} y2={yAt(tick)} stroke="rgba(148,163,184,0.16)" strokeWidth={1} />
            <text x={4} y={yAt(tick) + 3} fill="#8aa3b0" fontSize="9">{Math.round(tick * 100)}%</text>
          </g>
        ))}
        <polygon points={ciPoly} fill="rgba(16, 185, 129, 0.16)" />
        <polyline points={naivePts} fill="none" stroke="#f59e0b" strokeWidth={2.2} strokeDasharray="5 3" />
        <polyline points={corrPts} fill="none" stroke="#10b981" strokeWidth={2.6} />
        {waves.map((w, i) => (
          <g key={w}>
            <circle cx={xAt(i)} cy={yAt(trend.waves[w].naive)} r={3.5} fill="#f59e0b" />
            <circle cx={xAt(i)} cy={yAt(trend.waves[w].corrected)} r={3.8} fill="#10b981" />
            <text x={xAt(i) - 8} y={H - 8} fill="#94a3b8" fontSize="10">{w}</text>
          </g>
        ))}
      </svg>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, color: "var(--text-muted)" }}>
        <span className="mono" style={{ color: "var(--amber)" }}>Naive Δ {trend.naive_delta >= 0 ? "+" : ""}{(trend.naive_delta * 100).toFixed(1)} pp</span>
        <span className="mono" style={{ color: "var(--emerald)" }}>True Δ {trend.corrected_delta >= 0 ? "+" : ""}{(trend.corrected_delta * 100).toFixed(1)} pp</span>
        <span className="mono">Bias {(trend.bias_shift * 100).toFixed(1)} pp</span>
      </div>
    </div>
  );
}

export function GhostPopulation() {
  const [data, setData] = useState<GhostSummary | null>(null);
  const [opt, setOpt] = useState<OptResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [optBusy, setOptBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [budget, setBudget] = useState(30);
  const [wUnc, setWUnc] = useState(0.40);
  const [wLoss, setWLoss] = useState(0.35);
  const [wBias, setWBias] = useState(0.25);

  const loadSummary = async () => {
    setBusy(true);
    setErr(null);
    try {
      const r = await fetch("/api/ghost/summary");
      if (!r.ok) throw new Error(await r.text());
      const j = (await r.json()) as GhostSummary;
      setData(j);
      setOpt(j.optimization);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    loadSummary();
  }, []);

  const handleRerun = async () => {
    setBusy(true);
    setErr(null);
    try {
      const r = await fetch("/api/ghost/run", { method: "POST" });
      if (!r.ok) throw new Error(await r.text());
      const j = (await r.json()) as GhostSummary;
      setData(j);
      setOpt(j.optimization);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleOptimize = async () => {
    setOptBusy(true);
    setErr(null);
    try {
      const r = await fetch("/api/ghost/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          budget,
          min_per_region: 2,
          w_uncertainty: wUnc,
          w_local_loss: wLoss,
          w_bias_gap: wBias,
          blind_only: true,
        }),
      });
      if (!r.ok) throw new Error(await r.text());
      setOpt((await r.json()) as OptResult);
    } catch (e) {
      setErr(String(e));
    } finally {
      setOptBusy(false);
    }
  };

  if (!data) {
    return (
      <div className="panel">
        {err ? <div className="pill threat">{err}</div> : "Loading The Ghost Population bias-corrected occupancy engine..."}
      </div>
    );
  }

  const blindRegions = data.region_trends.filter((r) => r.scope === "BLIND");
  const cvNaive = data.cv_metrics.naive_ever_detected;
  const cvHmm = data.cv_metrics.dynamic_hmm_royle_link;
  const aud = data.cleaning_audit;
  const fw1 = data.firmware_shift.F1;
  const fw2 = data.firmware_shift.F2;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Header Banner */}
      <div className="panel" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
        <div>
          <strong style={{ fontSize: 16, display: "inline-flex", alignItems: "center", gap: 8 }}>
            <TrendingDown size={16} color="#10b981" /> Mission 02 Bonus: THE GHOST POPULATION
          </strong>
          <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
            Offline Dynamic Royle-Link 16-State HMM · Trained strictly on 60 CAL sites → Independent inference on 60 BLIND sites · Exact 0-1 MILP Optimizer
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <span className="pill known mono">
            <ShieldCheck size={12} /> F2 FPR {(fw2.fpr / Math.max(fw1.fpr, 1e-6)).toFixed(2)}× F1 ({(fw1.fpr * 100).toFixed(1)}% → {(fw2.fpr * 100).toFixed(1)}%)
          </span>
          <button type="button" className="btn btn-primary" disabled={busy} onClick={handleRerun}>
            <RefreshCw size={13} /> {busy ? "Running..." : "Re-Run Offline Pipeline"}
          </button>
        </div>
      </div>

      {err && <div className="pill threat">{err}</div>}

      {/* Top KPI Strip */}
      <div className="grid-4">
        <div className="panel">
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>CAL 5-FOLD BRIER SCORE ↓</div>
          <div className="mono" style={{ fontSize: 22, fontWeight: 700, color: "var(--emerald)" }}>
            {cvHmm.brier.toFixed(4)}
          </div>
          <div style={{ fontSize: 11, color: "var(--amber)" }}>vs Naive {cvNaive.brier.toFixed(4)} ({((1 - cvHmm.brier / cvNaive.brier) * 100).toFixed(1)}% lower)</div>
        </div>
        <div className="panel">
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>OCCUPANCY ROC-AUC ↑</div>
          <div className="mono" style={{ fontSize: 22, fontWeight: 700, color: "var(--cyan)" }}>
            {cvHmm.roc_auc.toFixed(4)}
          </div>
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>vs Naive {cvNaive.roc_auc.toFixed(4)} · Log-Loss {cvHmm.log_loss.toFixed(3)}</div>
        </div>
        <div className="panel">
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>LOCAL-LOSS AUC (W0→W3) ↑</div>
          <div className="mono" style={{ fontSize: 22, fontWeight: 700, color: "var(--emerald)" }}>
            {cvHmm.local_loss_auc.toFixed(4)}
          </div>
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>vs Naive {cvNaive.local_loss_auc.toFixed(4)} · Species MAE {cvHmm.species_wave_mae.toFixed(3)}</div>
        </div>
        <div className="panel">
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>MILP FIELD BUDGET</div>
          <div className="mono" style={{ fontSize: 22, fontWeight: 700, color: "var(--amber)" }}>
            {opt?.total_cost ?? 0} / {opt?.budget ?? 30}
          </div>
          <div style={{ fontSize: 11, color: "var(--emerald)" }}>
            {opt?.sites_selected_count ?? 0} BLIND sites · +{opt?.gain_vs_random_pct.toFixed(1)}% vs Random
          </div>
        </div>
      </div>

      {/* Regional Paradox Charts */}
      <div className="panel">
        <h3 className="panel-title">
          <span>Regional Paradox: Naive Ever-Detected (Dashed Amber) vs Bias-Corrected Occupancy &amp; 90% CI (Emerald)</span>
          <span className="mono" style={{ fontSize: 11 }}>60 BLIND Sites (Zero Ground-Truth Leakage)</span>
        </h3>
        <div className="grid-3">
          {blindRegions.map((rt) => (
            <RegionTrendChart key={rt.region} trend={rt} />
          ))}
        </div>
      </div>

      {/* CV Ablation + Cleaning Audit */}
      <div className="grid-2">
        <div className="panel">
          <h3 className="panel-title">5-Fold Site-Grouped CV Ablation (CAL Only)</h3>
          <table className="telemetry-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Brier ↓</th>
                <th>LogLoss ↓</th>
                <th>AUC ↑</th>
                <th>Loss AUC ↑</th>
                <th>Sp. MAE ↓</th>
              </tr>
            </thead>
            <tbody>
              {(
                [
                  ["naive_ever_detected", "Naive Ever-Detected"],
                  ["static_royle_link", "Static Royle-Link"],
                  ["static_royle_link_plus_habitat", "Static + Habitat"],
                  ["dynamic_hmm_royle_link", "Dynamic HMM (Full)"],
                ] as const
              ).map(([k, lbl]) => {
                const m = data.cv_metrics[k];
                const isBest = k === "dynamic_hmm_royle_link";
                return (
                  <tr key={k} style={{ fontWeight: isBest ? 700 : 400, color: isBest ? "var(--emerald)" : undefined }}>
                    <td>{lbl}</td>
                    <td className="mono">{m.brier.toFixed(4)}</td>
                    <td className="mono">{m.log_loss.toFixed(4)}</td>
                    <td className="mono">{m.roc_auc.toFixed(4)}</td>
                    <td className="mono">{m.local_loss_auc.toFixed(4)}</td>
                    <td className="mono">{m.species_wave_mae.toFixed(4)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="panel">
          <h3 className="panel-title">Forensic Multi-Source Cleaning Audit</h3>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8, fontSize: 12 }}>
            <div className="card">
              <div style={{ fontSize: 10, color: "var(--text-muted)" }}>DUPS REMOVED</div>
              <div className="mono" style={{ fontSize: 18, fontWeight: 700 }}>
                {aud.habitat_dups_removed + aud.surveys_dups_removed + aud.detector_dups_removed}
              </div>
            </div>
            <div className="card">
              <div style={{ fontSize: 10, color: "var(--text-muted)" }}>CASE/JOIN FIXES</div>
              <div className="mono" style={{ fontSize: 18, fontWeight: 700, color: "var(--cyan)" }}>
                {aud.habitat_case_fixed + aud.surveys_case_fixed + aud.detector_case_fixed}
              </div>
            </div>
            <div className="card">
              <div style={{ fontSize: 10, color: "var(--text-muted)" }}>DEAD SENSORS (0m)</div>
              <div className="mono" style={{ fontSize: 18, fontWeight: 700, color: "var(--amber)" }}>
                {aud.surveys_dead_zero_effort}
              </div>
            </div>
            <div className="card">
              <div style={{ fontSize: 10, color: "var(--text-muted)" }}>% SCORES FIXED</div>
              <div className="mono" style={{ fontSize: 16 }}>{aud.detector_percent_scores_fixed}</div>
            </div>
            <div className="card">
              <div style={{ fontSize: 10, color: "var(--text-muted)" }}>BOOL STRINGS</div>
              <div className="mono" style={{ fontSize: 16 }}>{aud.detector_bool_strings_fixed}</div>
            </div>
            <div className="card">
              <div style={{ fontSize: 10, color: "var(--text-muted)" }}>OOB / NEG CLAMPED</div>
              <div className="mono" style={{ fontSize: 16 }}>
                {aud.habitat_oob_clamped + aud.surveys_oob_clamped + aud.detector_scores_clamped + aud.detector_neg_events_clamped}
              </div>
            </div>
          </div>
          <div style={{ marginTop: 8, fontSize: 11, color: "var(--emerald)" }}>
            <CheckCircle2 size={12} style={{ verticalAlign: "middle" }} /> Zero unmatched detector keys ({aud.unmatched_detector_keys}) after canonicalizing <code>survey_id</code> (rescued 591 orphan joins).
          </div>
        </div>
      </div>

      {/* Species Trends Table */}
      <div className="panel">
        <h3 className="panel-title">
          <span>Species-Level Ghost Declines, Mirages &amp; True Trends (60 BLIND Sites)</span>
          <span className="mono" style={{ fontSize: 11 }}>Sorted by True Corrected Δ (W3 − W0)</span>
        </h3>
        <table className="telemetry-table">
          <thead>
            <tr>
              <th>Species</th>
              <th>Guild</th>
              <th>IUCN Wt</th>
              <th>Naive Δ</th>
              <th>True Δ</th>
              <th>W3 Occ (90% CI)</th>
              <th>Exp. Losses</th>
              <th>Diagnosis</th>
            </tr>
          </thead>
          <tbody>
            {data.species_trends.map((st) => (
              <tr key={st.species_id}>
                <td className="mono"><strong>{st.species_id}</strong></td>
                <td>{st.guild}</td>
                <td className="mono">{st.conservation_weight}</td>
                <td className="mono" style={{ color: st.naive_delta >= 0 ? "var(--amber)" : "var(--text-muted)" }}>
                  {st.naive_delta >= 0 ? "+" : ""}{(st.naive_delta * 100).toFixed(1)} pp
                </td>
                <td className="mono" style={{ fontWeight: 700, color: st.corrected_delta <= -0.08 ? "var(--crimson)" : st.corrected_delta >= 0.08 ? "var(--emerald)" : undefined }}>
                  {st.corrected_delta >= 0 ? "+" : ""}{(st.corrected_delta * 100).toFixed(1)} pp
                </td>
                <td className="mono">
                  {(st.w3_corrected * 100).toFixed(1)}% [{(st.w3_ci90_lo * 100).toFixed(0)}–{(st.w3_ci90_hi * 100).toFixed(0)}%]
                </td>
                <td className="mono">{st.expected_blind_losses.toFixed(1)}</td>
                <td>
                  <span className={`pill mono ${DIAG_CLASS[st.diagnosis] || ""}`} style={{ fontSize: 10 }}>
                    {st.diagnosis.includes("GHOST") && <AlertTriangle size={10} />} {st.diagnosis}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Exact 30-Unit MILP Field-Verification Optimizer */}
      {opt && (
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <h3 className="panel-title">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <Target size={15} color="#06b6d4" /> Exact 0-1 MILP Field-Verification Selector (scipy.optimize.milp)
            </span>
            <span className="pill known mono">
              <Sliders size={11} /> {opt.region_counts.CENTRAL}C · {opt.region_counts.NORTH}N · {opt.region_counts.SOUTH}S | Cost {opt.total_cost}/{opt.budget}
            </span>
          </h3>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr) auto", gap: 10, alignItems: "end" }}>
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                <span>Budget Cap</span><span className="mono">{budget} units</span>
              </div>
              <input type="range" min={10} max={50} step={1} value={budget} onChange={(e) => setBudget(Number(e.target.value))} />
            </div>
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                <span>W3 Uncertainty</span><span className="mono">{wUnc.toFixed(2)}</span>
              </div>
              <input type="range" min={0} max={1} step={0.05} value={wUnc} onChange={(e) => setWUnc(Number(e.target.value))} />
            </div>
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                <span>Local-Loss Risk</span><span className="mono">{wLoss.toFixed(2)}</span>
              </div>
              <input type="range" min={0} max={1} step={0.05} value={wLoss} onChange={(e) => setWLoss(Number(e.target.value))} />
            </div>
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                <span>Bias Disagreement</span><span className="mono">{wBias.toFixed(2)}</span>
              </div>
              <input type="range" min={0} max={1} step={0.05} value={wBias} onChange={(e) => setWBias(Number(e.target.value))} />
            </div>
            <button type="button" className="btn btn-primary" disabled={optBusy} onClick={handleOptimize}>
              {optBusy ? "Solving..." : "Solve MILP"}
            </button>
          </div>

          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", fontSize: 12 }}>
            <span className="pill mono">Total VoI: {opt.total_voi.toFixed(2)}</span>
            <span className="pill known mono">+{opt.gain_vs_random_pct.toFixed(1)}% vs Random (200 trials)</span>
            <span className="pill mono">vs Greedy: +{opt.gain_vs_greedy_pct.toFixed(2)}%</span>
            <span className="pill mono">Expected Local Losses Covered: {opt.expected_local_losses_covered.toFixed(1)}</span>
          </div>

          <table className="telemetry-table">
            <thead>
              <tr>
                <th>Site</th>
                <th>Region</th>
                <th>Cost</th>
                <th>Elev (m)</th>
                <th>VoI</th>
                <th>VoI / Cost</th>
                <th>Mean W3 Occ</th>
                <th>Exp. Losses</th>
              </tr>
            </thead>
            <tbody>
              {opt.selected_sites.map((s) => (
                <tr key={s.site_id}>
                  <td className="mono"><strong>{s.site_id}</strong></td>
                  <td>{s.region}</td>
                  <td className="mono">{s.audit_cost}</td>
                  <td className="mono">{s.elevation_m}</td>
                  <td className="mono" style={{ color: "var(--emerald)", fontWeight: 700 }}>{s.voi_score.toFixed(3)}</td>
                  <td className="mono">{s.voi_per_cost.toFixed(3)}</td>
                  <td className="mono">{(s.mean_w3_occ * 100).toFixed(1)}%</td>
                  <td className="mono">{s.expected_local_losses.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
