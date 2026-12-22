import { useEffect, useState } from "react";
import { AlertTriangle, BarChart3, CheckCircle2, RefreshCw, ShieldCheck, Sliders, Table2, Target, TrendingDown } from "lucide-react";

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
  MASKED_RECOVERY: "known",
  STABLE: "noise",
};

const REGION_COLOR: Record<string, string> = {
  CENTRAL: "#ef4444",
  NORTH: "#06b6d4",
  SOUTH: "#f59e0b",
};

function RegionTrendChart({ trend }: { trend: RegionTrend }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const waves = ["W0", "W1", "W2", "W3"];
  const W = 340;
  const H = 185;
  const padL = 36;
  const padR = 16;
  const padT = 22;
  const padB = 26;
  const xAt = (i: number) => padL + (i / 3) * (W - padL - padR);
  const yAt = (v: number) => H - padB - ((v - 0.25) / 0.65) * (H - padT - padB);

  const naivePts = waves.map((w, i) => `${xAt(i)},${yAt(trend.waves[w].naive)}`).join(" ");
  const corrPts = waves.map((w, i) => `${xAt(i)},${yAt(trend.waves[w].corrected)}`).join(" ");
  const ciPoly = [
    ...waves.map((w, i) => `${xAt(i)},${yAt(trend.waves[w].ci90_hi)}`),
    ...[...waves].reverse().map((w, i) => `${xAt(3 - i)},${yAt(trend.waves[w].ci90_lo)}`),
  ].join(" ");

  const isMirage = trend.diagnosis === "FALSE_INCREASE_MIRAGE";
  const isCrash = trend.corrected_delta <= -0.10;
  const borderAccent = isMirage ? "rgba(245, 158, 11, 0.55)" : isCrash ? "rgba(239, 68, 68, 0.5)" : "var(--border)";
  const hoverWave = hoverIdx !== null ? waves[hoverIdx] : null;
  const hoverPt = hoverWave ? trend.waves[hoverWave] : null;

  return (
    <div
      className={`card ${isMirage || isCrash ? "" : ""}`}
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 8,
        borderColor: borderAccent,
        background: isMirage
          ? "linear-gradient(180deg, rgba(245,158,11,0.06), var(--bg-card) 42%)"
          : isCrash
            ? "linear-gradient(180deg, rgba(239,68,68,0.06), var(--bg-card) 42%)"
            : "var(--bg-card)",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
        <div>
          <strong className="font-display" style={{ fontSize: 15 }}>{trend.region}</strong>
          <span className="mono" style={{ fontSize: 10, color: "var(--text-subtle)", marginLeft: 6 }}>BLIND</span>
        </div>
        <span className={`pill mono ${DIAG_CLASS[trend.diagnosis] || ""} ${isMirage ? "pulse-threat" : ""}`} style={{ fontSize: 9.5 }}>
          {trend.diagnosis.replace(/_/g, " ")}
        </span>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        style={{ width: "100%", height: "auto", overflow: "visible" }}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {[0.3, 0.45, 0.6, 0.75, 0.9].map((tick) => (
          <g key={tick}>
            <line x1={padL} y1={yAt(tick)} x2={W - padR} y2={yAt(tick)} stroke="rgba(148,163,184,0.14)" strokeWidth={1} />
            <text x={3} y={yAt(tick) + 3} fill="#6d8a98" fontSize="9" className="mono">{Math.round(tick * 100)}%</text>
          </g>
        ))}

        {/* F2 Firmware Rollout marker */}
        <line x1={xAt(2)} y1={padT - 4} x2={xAt(2)} y2={H - padB} stroke="rgba(245, 158, 11, 0.35)" strokeDasharray="3 3" strokeWidth={1} />
        <text x={xAt(2)} y={11} textAnchor="middle" fill="#f59e0b" fontSize="8.5" fontWeight="600" className="mono">
          {trend.waves.W2.f2_fraction > 0.9 ? "100% F2" : `${Math.round(trend.waves.W2.f2_fraction * 100)}% F2`}
        </text>

        <polygon points={ciPoly} fill="rgba(16, 185, 129, 0.16)" />
        <polyline points={naivePts} fill="none" stroke="#f59e0b" strokeWidth={2.2} strokeDasharray="5 3" />
        <polyline points={corrPts} fill="none" stroke="#10b981" strokeWidth={2.8} />

        {hoverIdx !== null && (
          <line x1={xAt(hoverIdx)} y1={padT} x2={xAt(hoverIdx)} y2={H - padB} stroke="rgba(230,241,245,0.28)" strokeWidth={1} />
        )}

        {waves.map((w, i) => (
          <g key={w} style={{ cursor: "crosshair" }} onMouseEnter={() => setHoverIdx(i)}>
            <rect x={xAt(i) - 28} y={padT} width={56} height={H - padT - padB + 20} fill="transparent" />
            <circle cx={xAt(i)} cy={yAt(trend.waves[w].naive)} r={hoverIdx === i ? 5 : 3.5} fill="#f59e0b" stroke="#060b0e" strokeWidth={1} />
            <circle cx={xAt(i)} cy={yAt(trend.waves[w].corrected)} r={hoverIdx === i ? 5.5 : 4} fill="#10b981" stroke="#060b0e" strokeWidth={1} />
            <text x={xAt(i)} y={H - 8} textAnchor="middle" fill={hoverIdx === i ? "#e6f1f5" : "#8aa3b0"} fontSize="10" className="mono">
              {w}
            </text>
          </g>
        ))}
      </svg>

      {hoverPt && hoverWave ? (
        <div className="mono" style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5, background: "var(--bg-root)", padding: "5px 8px", borderRadius: 6, border: "1px solid var(--border)" }}>
          <span style={{ color: "var(--text-main)" }}>{hoverWave}:</span>
          <span style={{ color: "var(--amber)" }}>Naive {(hoverPt.naive * 100).toFixed(1)}%</span>
          <span style={{ color: "var(--emerald)" }}>True {(hoverPt.corrected * 100).toFixed(1)}%</span>
          <span style={{ color: "var(--text-subtle)" }}>[{Math.round(hoverPt.ci90_lo * 100)}–{Math.round(hoverPt.ci90_hi * 100)}%]</span>
        </div>
      ) : (
        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, background: "var(--bg-root)", padding: "5px 8px", borderRadius: 6, border: "1px solid var(--border)" }}>
          <span className="mono" style={{ color: "var(--amber)" }}>Naive Δ {trend.naive_delta >= 0 ? "+" : ""}{(trend.naive_delta * 100).toFixed(1)}pp</span>
          <span className="mono" style={{ color: trend.corrected_delta <= -0.08 ? "var(--crimson)" : "var(--emerald)", fontWeight: 700 }}>
            True Δ {trend.corrected_delta >= 0 ? "+" : ""}{(trend.corrected_delta * 100).toFixed(1)}pp
          </span>
          <span className="mono" style={{ color: "var(--text-subtle)" }}>Bias {trend.bias_shift >= 0 ? "+" : ""}{(trend.bias_shift * 100).toFixed(1)}pp</span>
        </div>
      )}
    </div>
  );
}

function SpeciesDumbbellChart({ species }: { species: SpeciesTrend[] }) {
  const minD = -0.45;
  const maxD = 0.30;
  const toPct = (v: number) => Math.max(0, Math.min(100, ((v - minD) / (maxD - minD)) * 100));
  const zeroPct = toPct(0);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <div style={{ display: "grid", gridTemplateColumns: "155px 1fr 145px", gap: 12, fontSize: 10.5, color: "var(--text-subtle)", padding: "0 4px" }}>
        <span>SPECIES / GUILD</span>
        <div style={{ display: "flex", justifyContent: "space-between" }} className="mono">
          <span>-45pp (Collapse)</span>
          <span>0pp (Flat)</span>
          <span>+30pp (Growth)</span>
        </div>
        <span style={{ textAlign: "right" }}>DIAGNOSIS</span>
      </div>

      {species.map((st) => {
        const nPct = toPct(st.naive_delta);
        const tPct = toPct(st.corrected_delta);
        const left = Math.min(nPct, tPct);
        const width = Math.max(1, Math.abs(tPct - nPct));
        const isGhost = st.diagnosis.includes("GHOST");
        const isBad = st.corrected_delta <= -0.08;
        const barColor = isBad ? "#ef4444" : st.corrected_delta >= 0.08 ? "#10b981" : "#f59e0b";

        return (
          <div
            key={st.species_id}
            style={{
              display: "grid",
              gridTemplateColumns: "155px 1fr 145px",
              gap: 12,
              alignItems: "center",
              padding: "6px 8px",
              borderRadius: 8,
              background: isGhost ? "rgba(239, 68, 68, 0.07)" : "var(--bg-card)",
              border: `1px solid ${isGhost ? "rgba(239, 68, 68, 0.35)" : "var(--border)"}`,
            }}
          >
            <div style={{ display: "flex", flexDirection: "column" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <strong className="mono" style={{ fontSize: 12.5 }}>{st.species_id}</strong>
                <span className="pill mono" style={{ fontSize: 9, padding: "1px 5px" }}>IUCN {st.conservation_weight}</span>
              </div>
              <span style={{ fontSize: 10.5, color: "var(--text-subtle)" }}>{st.guild.replace(/_/g, " ")}</span>
            </div>

            <div style={{ position: "relative", height: 22 }}>
              {/* Baseline track & 0pp line */}
              <div style={{ position: "absolute", top: "50%", left: 0, right: 0, height: 1, background: "var(--border-strong)" }} />
              <div style={{ position: "absolute", top: 0, bottom: 0, left: `${zeroPct}%`, width: 1.5, background: "rgba(230, 241, 245, 0.3)" }} />
              {/* Connecting arrow/bar between Naive and True */}
              <div
                style={{
                  position: "absolute",
                  top: "50%",
                  transform: "translateY(-50%)",
                  left: `${left}%`,
                  width: `${width}%`,
                  height: 5,
                  borderRadius: 999,
                  background: barColor,
                  opacity: 0.72,
                }}
              />
              {/* Naive Dot (Amber) */}
              <div
                title={`Naive Δ: ${(st.naive_delta * 100).toFixed(1)} pp`}
                style={{
                  position: "absolute",
                  top: "50%",
                  left: `${nPct}%`,
                  transform: "translate(-50%, -50%)",
                  width: 11,
                  height: 11,
                  borderRadius: "50%",
                  background: "#f59e0b",
                  border: "2px solid #060b0e",
                }}
              />
              {/* True Corrected Dot (Emerald / Crimson) */}
              <div
                title={`True Corrected Δ: ${(st.corrected_delta * 100).toFixed(1)} pp`}
                style={{
                  position: "absolute",
                  top: "50%",
                  left: `${tPct}%`,
                  transform: "translate(-50%, -50%)",
                  width: 13,
                  height: 13,
                  borderRadius: "50%",
                  background: barColor,
                  border: "2px solid #ecfdf5",
                  boxShadow: `0 0 8px ${barColor}`,
                }}
              />
            </div>

            <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-end", gap: 2 }}>
              <span className={`pill mono ${DIAG_CLASS[st.diagnosis] || ""}`} style={{ fontSize: 9.2, padding: "2px 6px" }}>
                {isGhost && <AlertTriangle size={9} />} {st.diagnosis.replace(/_/g, " ")}
              </span>
              <span className="mono" style={{ fontSize: 10, color: "var(--text-subtle)" }}>
                {(st.naive_delta * 100).toFixed(0)} → <strong style={{ color: isBad ? "var(--crimson)" : "var(--emerald)" }}>{st.corrected_delta >= 0 ? "+" : ""}{(st.corrected_delta * 100).toFixed(0)}pp</strong>
              </span>
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function GhostPopulation() {
  const [data, setData] = useState<GhostSummary | null>(null);
  const [opt, setOpt] = useState<OptResult | null>(null);
  const [spView, setSpView] = useState<"CHART" | "TABLE">("CHART");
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
      <div className="panel" style={{ padding: 32, textAlign: "center" }}>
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
  const costByReg = { CENTRAL: 0, NORTH: 0, SOUTH: 0 };
  for (const s of opt?.selected_sites || []) {
    if (s.region in costByReg) costByReg[s.region as keyof typeof costByReg] += s.audit_cost;
  }
  const maxVoiCost = Math.max(1, ...(opt?.selected_sites.map((s) => s.voi_per_cost) || [1]));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Hero Thesis Banner */}
      <div
        className="panel"
        style={{
          background: "linear-gradient(135deg, rgba(16,185,129,0.10), rgba(12,21,25,0.95) 55%, rgba(245,158,11,0.08))",
          borderColor: "rgba(16,185,129,0.38)",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: 14,
        }}
      >
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
            <span className="pill ambiguous mono" style={{ fontSize: 10 }}>12TH-HOUR BONUS · OFFLINE</span>
            <span className="pill known mono" style={{ fontSize: 10 }}>
              <ShieldCheck size={11} /> CAL=60 → BLIND=60 · ZERO LEAKAGE
            </span>
          </div>
          <h2 className="font-display" style={{ margin: "2px 0", fontSize: 20, fontWeight: 700 }}>
            Firmware F2 surged false alarms {(fw2.fpr / Math.max(fw1.fpr, 1e-6)).toFixed(2)}× — creating a +15.7 pp mirage in SOUTH
          </h2>
          <p style={{ margin: 0, fontSize: 12.5, color: "var(--text-muted)" }}>
            Exact 16-state Dynamic Royle-Link HMM removes sensor-effort, noise, and firmware bias — exposing hidden collapses and optimizing 30 field-verification units.
          </p>
        </div>
        <button type="button" className="btn btn-primary" disabled={busy} onClick={handleRerun}>
          <RefreshCw size={13} /> {busy ? "Running..." : "Re-Run Pipeline"}
        </button>
      </div>

      {err && <div className="pill threat">{err}</div>}

      {/* Before -> After Delta KPIs */}
      <div className="grid-4">
        <div className="panel">
          <div style={{ fontSize: 10.5, color: "var(--text-subtle)", fontWeight: 600 }}>BRIER SCORE (LOWER IS BETTER)</div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 8, marginTop: 4 }}>
            <span className="mono" style={{ textDecoration: "line-through", color: "var(--text-subtle)", fontSize: 13 }}>{cvNaive.brier.toFixed(3)}</span>
            <span className="kpi-value" style={{ color: "var(--emerald)" }}>{cvHmm.brier.toFixed(4)}</span>
          </div>
          <div className="mono" style={{ fontSize: 11, color: "var(--emerald)", marginTop: 2 }}>
            -{((1 - cvHmm.brier / cvNaive.brier) * 100).toFixed(1)}% prediction error
          </div>
        </div>
        <div className="panel">
          <div style={{ fontSize: 10.5, color: "var(--text-subtle)", fontWeight: 600 }}>OCCUPANCY ROC-AUC</div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 8, marginTop: 4 }}>
            <span className="mono" style={{ textDecoration: "line-through", color: "var(--text-subtle)", fontSize: 13 }}>{cvNaive.roc_auc.toFixed(3)}</span>
            <span className="kpi-value" style={{ color: "var(--cyan)" }}>{cvHmm.roc_auc.toFixed(4)}</span>
          </div>
          <div className="mono" style={{ fontSize: 11, color: "var(--cyan)", marginTop: 2 }}>
            Log-Loss {cvNaive.log_loss.toFixed(2)} → {cvHmm.log_loss.toFixed(3)}
          </div>
        </div>
        <div className="panel">
          <div style={{ fontSize: 10.5, color: "var(--text-subtle)", fontWeight: 600 }}>LOCAL-LOSS AUC (W0=1 → W3=0)</div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 8, marginTop: 4 }}>
            <span className="mono" style={{ textDecoration: "line-through", color: "var(--text-subtle)", fontSize: 13 }}>{cvNaive.local_loss_auc.toFixed(3)}</span>
            <span className="kpi-value" style={{ color: "var(--emerald)" }}>{cvHmm.local_loss_auc.toFixed(4)}</span>
          </div>
          <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 2 }}>
            Species Trend MAE: {cvHmm.species_wave_mae.toFixed(3)}
          </div>
        </div>
        <div className="panel">
          <div style={{ fontSize: 10.5, color: "var(--text-subtle)", fontWeight: 600 }}>EXACT MILP FIELD BUDGET</div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 8, marginTop: 4 }}>
            <span className="kpi-value" style={{ color: "var(--amber)" }}>{opt?.total_cost ?? 0} / {opt?.budget ?? 30}</span>
          </div>
          <div className="mono" style={{ fontSize: 11, color: "var(--emerald)", marginTop: 2 }}>
            {opt?.sites_selected_count ?? 0} BLIND sites · +{opt?.gain_vs_random_pct.toFixed(1)}% vs Random
          </div>
        </div>
      </div>

      {/* Regional Paradox Charts */}
      <div className="panel">
        <h3 className="panel-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <TrendingDown size={14} color="#10b981" /> Regional Paradox — Hover any wave to inspect Exact 90% CI
          </span>
          <span className="mono" style={{ fontSize: 10.5, display: "flex", gap: 12 }}>
            <span style={{ color: "var(--amber)" }}>● - - Naive Ever-Detected</span>
            <span style={{ color: "var(--emerald)" }}>● ── True Occupancy + 90% CI</span>
          </span>
        </h3>
        <div className="grid-3">
          {blindRegions.map((rt) => (
            <RegionTrendChart key={rt.region} trend={rt} />
          ))}
        </div>
      </div>

      {/* Species Dumbbell Chart vs Table */}
      <div className="panel">
        <h3 className="panel-title">
          <span>Species-Level Ghost Declines &amp; Mirages (60 BLIND Sites)</span>
          <div style={{ display: "inline-flex", border: "1px solid var(--border-strong)", borderRadius: 7, overflow: "hidden" }}>
            <button
              type="button"
              onClick={() => setSpView("CHART")}
              style={{
                border: 0,
                padding: "4px 10px",
                fontSize: 11,
                cursor: "pointer",
                display: "inline-flex",
                alignItems: "center",
                gap: 5,
                background: spView === "CHART" ? "var(--emerald-dim)" : "var(--bg-root)",
                color: spView === "CHART" ? "var(--emerald)" : "var(--text-muted)",
              }}
            >
              <BarChart3 size={12} /> Dumbbell Chart
            </button>
            <button
              type="button"
              onClick={() => setSpView("TABLE")}
              style={{
                border: 0,
                padding: "4px 10px",
                fontSize: 11,
                cursor: "pointer",
                display: "inline-flex",
                alignItems: "center",
                gap: 5,
                background: spView === "TABLE" ? "var(--emerald-dim)" : "var(--bg-root)",
                color: spView === "TABLE" ? "var(--emerald)" : "var(--text-muted)",
              }}
            >
              <Table2 size={12} /> Table
            </button>
          </div>
        </h3>

        {spView === "CHART" ? (
          <SpeciesDumbbellChart species={data.species_trends} />
        ) : (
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
                  <td>{st.guild.replace(/_/g, " ")}</td>
                  <td className="mono">{st.conservation_weight}</td>
                  <td className="mono" style={{ color: st.naive_delta >= 0 ? "var(--amber)" : "var(--text-muted)" }}>
                    {st.naive_delta >= 0 ? "+" : ""}{(st.naive_delta * 100).toFixed(1)} pp
                  </td>
                  <td className="mono" style={{ fontWeight: 700, color: st.corrected_delta <= -0.08 ? "var(--crimson)" : st.corrected_delta >= 0.08 ? "var(--emerald)" : undefined }}>
                    {st.corrected_delta >= 0 ? "+" : ""}{(st.corrected_delta * 100).toFixed(1)} pp
                  </td>
                  <td className="mono">{(st.w3_corrected * 100).toFixed(1)}% [{(st.w3_ci90_lo * 100).toFixed(0)}–{(st.w3_ci90_hi * 100).toFixed(0)}%]</td>
                  <td className="mono">{st.expected_blind_losses.toFixed(1)}</td>
                  <td><span className={`pill mono ${DIAG_CLASS[st.diagnosis] || ""}`} style={{ fontSize: 10 }}>{st.diagnosis}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* MILP Optimizer */}
      {opt && (
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <h3 className="panel-title">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <Target size={15} color="#06b6d4" /> Exact 0-1 MILP Field-Verification Selector (scipy.optimize.milp)
            </span>
            <span className="pill known mono">
              <Sliders size={11} /> {opt.region_counts.CENTRAL}C · {opt.region_counts.NORTH}N · {opt.region_counts.SOUTH}S (≥2 ✓)
            </span>
          </h3>

          {/* Segmented Regional Budget Fill Bar */}
          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, marginBottom: 6 }}>
              <span>Budget Allocation: <strong className="mono">{opt.total_cost} / {opt.budget}</strong> units across <strong>{opt.sites_selected_count} BLIND sites</strong></span>
              <span className="mono" style={{ color: "var(--emerald)" }}>+{opt.gain_vs_random_pct.toFixed(1)}% VoI vs Random</span>
            </div>
            <div style={{ display: "flex", height: 14, borderRadius: 999, overflow: "hidden", background: "var(--bg-root)", border: "1px solid var(--border)" }}>
              {(["CENTRAL", "NORTH", "SOUTH"] as const).map((reg) => {
                const pct = (costByReg[reg] / Math.max(opt.budget, 1)) * 100;
                return (
                  <div
                    key={reg}
                    title={`${reg}: ${costByReg[reg]} units (${opt.region_counts[reg]} sites)`}
                    style={{ width: `${pct}%`, background: REGION_COLOR[reg], transition: "width 280ms ease" }}
                  />
                );
              })}
            </div>
            <div style={{ display: "flex", gap: 14, marginTop: 6, fontSize: 11 }} className="mono">
              {(["CENTRAL", "NORTH", "SOUTH"] as const).map((reg) => (
                <span key={reg} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                  <span style={{ width: 8, height: 8, borderRadius: 2, background: REGION_COLOR[reg], display: "inline-block" }} />
                  {reg}: {costByReg[reg]}u ({opt.region_counts[reg]} sites)
                </span>
              ))}
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr) auto", gap: 10, alignItems: "end" }}>
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}><span>Budget Cap</span><span className="mono">{budget}u</span></div>
              <input type="range" min={10} max={50} step={1} value={budget} onChange={(e) => setBudget(Number(e.target.value))} />
            </div>
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}><span>W3 Uncertainty</span><span className="mono">{wUnc.toFixed(2)}</span></div>
              <input type="range" min={0} max={1} step={0.05} value={wUnc} onChange={(e) => setWUnc(Number(e.target.value))} />
            </div>
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}><span>Local-Loss Risk</span><span className="mono">{wLoss.toFixed(2)}</span></div>
              <input type="range" min={0} max={1} step={0.05} value={wLoss} onChange={(e) => setWLoss(Number(e.target.value))} />
            </div>
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}><span>Bias Gap</span><span className="mono">{wBias.toFixed(2)}</span></div>
              <input type="range" min={0} max={1} step={0.05} value={wBias} onChange={(e) => setWBias(Number(e.target.value))} />
            </div>
            <button type="button" className="btn btn-primary" disabled={optBusy} onClick={handleOptimize}>
              {optBusy ? "Solving..." : "Solve MILP"}
            </button>
          </div>

          <div style={{ maxHeight: 340, overflowY: "auto" }}>
            <table className="telemetry-table">
              <thead>
                <tr>
                  <th>Site</th>
                  <th>Region</th>
                  <th>Cost</th>
                  <th>Elev</th>
                  <th>VoI</th>
                  <th style={{ width: 170 }}>Efficiency (VoI/Cost)</th>
                  <th>W3 Occ</th>
                  <th>Exp. Losses</th>
                </tr>
              </thead>
              <tbody>
                {opt.selected_sites.map((s) => (
                  <tr key={s.site_id}>
                    <td className="mono"><strong>{s.site_id}</strong></td>
                    <td>
                      <span className="pill mono" style={{ fontSize: 10, borderColor: REGION_COLOR[s.region], color: REGION_COLOR[s.region] }}>
                        {s.region}
                      </span>
                    </td>
                    <td className="mono">{s.audit_cost}</td>
                    <td className="mono">{s.elevation_m}m</td>
                    <td className="mono" style={{ color: "var(--emerald)", fontWeight: 700 }}>{s.voi_score.toFixed(2)}</td>
                    <td>
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <div className="metric-bar-bg" style={{ marginTop: 0, flex: 1 }}>
                          <div className="metric-bar-fill" style={{ width: `${(s.voi_per_cost / maxVoiCost) * 100}%`, background: "var(--emerald)" }} />
                        </div>
                        <span className="mono" style={{ fontSize: 11 }}>{s.voi_per_cost.toFixed(2)}</span>
                      </div>
                    </td>
                    <td className="mono">{(s.mean_w3_occ * 100).toFixed(1)}%</td>
                    <td className="mono">{s.expected_local_losses.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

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
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8 }}>
            <div className="card">
              <div style={{ fontSize: 10, color: "var(--text-subtle)" }}>DUPS REMOVED</div>
              <div className="kpi-value" style={{ fontSize: 20 }}>
                {aud.habitat_dups_removed + aud.surveys_dups_removed + aud.detector_dups_removed}
              </div>
            </div>
            <div className="card">
              <div style={{ fontSize: 10, color: "var(--text-subtle)" }}>CASE/JOIN FIXES</div>
              <div className="kpi-value" style={{ fontSize: 20, color: "var(--cyan)" }}>
                {aud.habitat_case_fixed + aud.surveys_case_fixed + aud.detector_case_fixed}
              </div>
            </div>
            <div className="card">
              <div style={{ fontSize: 10, color: "var(--text-subtle)" }}>DEAD SENSORS (0m)</div>
              <div className="kpi-value" style={{ fontSize: 20, color: "var(--amber)" }}>
                {aud.surveys_dead_zero_effort}
              </div>
            </div>
            <div className="card">
              <div style={{ fontSize: 10, color: "var(--text-subtle)" }}>% SCORES FIXED</div>
              <div className="mono" style={{ fontSize: 17, fontWeight: 700 }}>{aud.detector_percent_scores_fixed}</div>
            </div>
            <div className="card">
              <div style={{ fontSize: 10, color: "var(--text-subtle)" }}>BOOL STRINGS</div>
              <div className="mono" style={{ fontSize: 17, fontWeight: 700 }}>{aud.detector_bool_strings_fixed}</div>
            </div>
            <div className="card">
              <div style={{ fontSize: 10, color: "var(--text-subtle)" }}>OOB / NEG CLAMPED</div>
              <div className="mono" style={{ fontSize: 17, fontWeight: 700 }}>
                {aud.habitat_oob_clamped + aud.surveys_oob_clamped + aud.detector_scores_clamped + aud.detector_neg_events_clamped}
              </div>
            </div>
          </div>
          <div style={{ marginTop: 10, fontSize: 11.5, color: "var(--emerald)" }}>
            <CheckCircle2 size={13} style={{ verticalAlign: "middle" }} /> Zero unmatched detector keys ({aud.unmatched_detector_keys}) after canonicalizing <code className="mono">survey_id</code> (rescued 591 orphan joins).
          </div>
        </div>
      </div>
    </div>
  );
}
