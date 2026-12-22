import { useEffect, useState } from "react";
import { Award, CheckCircle2, Database, PlayCircle, ShieldAlert, ShieldCheck } from "lucide-react";
import { canopyApi } from "../api/client";
import type { BenchmarkHistoryResponse, ProvenanceResponse } from "../types/canopy";

interface LeakageAudit {
  passed?: boolean;
  known_species_count?: number;
  held_out_species_count?: number;
  species_overlap?: number;
  sft_heldout_leaks?: number;
  cross_split_hash_overlap?: number;
}

function MetricTile({ label, value, color }: { label: string; value?: number | null; color: string }) {
  const pct = value == null ? 0 : Math.max(0, Math.min(100, value * 100));
  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
        <span style={{ color: "var(--text-muted)" }}>{label}</span>
        <strong className="mono" style={{ fontSize: 15, color }}>{value == null ? "N/A" : value.toFixed(4)}</strong>
      </div>
      <div className="metric-bar-bg">
        <div className="metric-bar-fill" style={{ width: `${pct}%`, background: color }} />
      </div>
    </div>
  );
}

export function ProvenanceEval() {
  const [prov, setProv] = useState<ProvenanceResponse | null>(null);
  const [bench, setBench] = useState<BenchmarkHistoryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const [evalErr, setEvalErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    setLoading(true);
    setLoadErr(null);
    try {
      const [p, b] = await Promise.all([canopyApi.getProvenance(), canopyApi.getEvalResults()]);
      setProv(p);
      setBench(b);
    } catch (e) {
      setLoadErr(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const handleRunEval = async () => {
    setBusy(true);
    setEvalErr(null);
    try {
      await canopyApi.runEval();
      await load();
    } catch (e) {
      setEvalErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  if (loading && !prov && !bench) {
    return <div className="panel" style={{ padding: 28, textAlign: "center" }}>Loading provenance, Adaption receipts &amp; evaluation history...</div>;
  }

  if (loadErr && !prov && !bench) {
    return (
      <div className="panel" style={{ padding: 28, textAlign: "center", display: "flex", flexDirection: "column", gap: 10, alignItems: "center" }}>
        <div className="pill threat" style={{ whiteSpace: "normal" }}>Failed to load provenance/eval data: {loadErr}</div>
        <button type="button" className="btn btn-primary" onClick={() => void load()}>Retry</button>
      </div>
    );
  }

  const latest = bench?.latest;
  const adaptRun = prov?.adaption_runs.find((r) => r.run_type === "adaptive_data");
  const asRun = prov?.adaption_runs.find((r) => r.run_type === "autoscientist");
  const rawLeak = latest?.metrics_detail?.leakage_audit;
  const leakageAudit: LeakageAudit | null =
    rawLeak && typeof rawLeak === "object" ? (rawLeak as LeakageAudit) : null;
  const auditState: "PASSED" | "FAILED" | "PENDING" =
    leakageAudit == null
      ? "PENDING"
      : leakageAudit.passed === true
        ? "PASSED"
        : leakageAudit.passed === false
          ? "FAILED"
          : "PENDING";
  const auditColor =
    auditState === "PASSED"
      ? "var(--emerald)"
      : auditState === "FAILED"
        ? "var(--crimson)"
        : "var(--text-muted)";
  const auditBorder =
    auditState === "PASSED"
      ? "rgba(16,185,129,0.35)"
      : auditState === "FAILED"
        ? "rgba(239,68,68,0.45)"
        : "var(--border)";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {evalErr && (
        <div className="pill threat" style={{ whiteSpace: "normal", borderRadius: 8, padding: "7px 12px" }}>
          Evaluation failed: {evalErr}
        </div>
      )}

      {/* Adaption AI Highlight Strip */}
      <div className="grid-3">
        <div className="panel" style={{ borderColor: "rgba(16,185,129,0.4)" }}>
          <div style={{ fontSize: 10.5, color: "var(--emerald)", fontWeight: 700, display: "flex", alignItems: "center", gap: 5 }}>
            <Award size={13} /> ADAPTION · ADAPTIVE DATA
          </div>
          <div className="kpi-value" style={{ color: "var(--emerald)", marginTop: 4 }}>
            {adaptRun?.score_before != null
              ? `${adaptRun.score_before.toFixed(1)} → ${adaptRun.score_after != null ? adaptRun.score_after.toFixed(1) : "—"}`
              : "Logged"}
          </div>
          <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
            {adaptRun?.improvement_percent != null ? `+${adaptRun.improvement_percent.toFixed(1)}% quality uplift · ${adaptRun.row_count} rows` : "Grounded ecology dataset"}
          </div>
        </div>

        <div className="panel" style={{ borderColor: "rgba(6,182,212,0.4)" }}>
          <div style={{ fontSize: 10.5, color: "var(--cyan)", fontWeight: 700, display: "flex", alignItems: "center", gap: 5 }}>
            <ShieldCheck size={13} /> ADAPTION · AUTOSCIENTIST
          </div>
          <div className="kpi-value" style={{ color: "var(--cyan)", marginTop: 4 }}>
            {asRun?.achieved_win_rate != null ? `${(asRun.achieved_win_rate * 100).toFixed(1)}% Win` : "Not Logged"}
          </div>
          <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
            {asRun
              ? `${asRun.base_model || "Unknown model"} · ${asRun.row_count} rows`
              : "No AutoScientist receipt recorded"}
          </div>
        </div>

        <div className="panel" style={{ borderColor: auditBorder }}>
          <div style={{ fontSize: 10.5, color: auditColor, fontWeight: 700, display: "flex", alignItems: "center", gap: 5 }}>
            {auditState === "PASSED" ? <CheckCircle2 size={13} /> : <ShieldAlert size={13} />} LEAKAGE AUDIT CERTIFICATE
          </div>
          <div className="kpi-value" style={{ color: auditColor, marginTop: 4 }}>{auditState}</div>
          <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
            {leakageAudit
              ? `${leakageAudit.species_overlap ?? "—"} species overlaps · ${leakageAudit.sft_heldout_leaks ?? "—"} SFT leaks · ${leakageAudit.cross_split_hash_overlap ?? "—"} hash collisions`
              : "Run evaluation to generate live leakage audit"}
          </div>
        </div>
      </div>

      {/* Immutable Receipts Table */}
      <div className="panel" style={{ overflowX: "auto" }}>
        <h3 className="panel-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <Award size={14} color="#10b981" /> Adaption AI Utilization Receipts
          </span>
          <span className="mono" style={{ fontSize: 10.5 }}>data/adaption_receipts/*.json</span>
        </h3>
        {(!prov || prov.adaption_runs.length === 0) ? (
          <div className="card" style={{ fontSize: 12, color: "var(--text-muted)" }}>No Adaption API runs recorded yet.</div>
        ) : (
          <table className="telemetry-table">
            <thead>
              <tr>
                <th>Run Type</th>
                <th>Purpose</th>
                <th>Rows</th>
                <th>Score / Base Model</th>
                <th>Improvement</th>
                <th>Win Rate / Grade</th>
              </tr>
            </thead>
            <tbody>
              {prov.adaption_runs.map((r) => (
                <tr key={r.run_id}>
                  <td><span className="pill known mono" style={{ fontSize: 10 }}>{r.run_type}</span></td>
                  <td>{r.purpose}</td>
                  <td className="mono">{r.row_count}</td>
                  <td className="mono">
                    {r.score_before != null
                      ? `${r.score_before.toFixed(1)} → ${r.score_after != null ? r.score_after.toFixed(1) : "—"}`
                      : r.base_model || "—"}
                  </td>
                  <td className="mono" style={{ color: "var(--emerald)", fontWeight: 700 }}>
                    {r.improvement_percent != null ? `+${r.improvement_percent.toFixed(1)}%` : "—"}
                  </td>
                  <td className="mono">
                    {r.achieved_win_rate != null
                      ? `Win ${(r.achieved_win_rate * 100).toFixed(1)}%`
                      : r.grade_after
                        ? `${r.grade_before ?? "—"} → ${r.grade_after}`
                        : "Verified"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* Dataset Clarity + Non-Leaky Benchmark */}
      <div className="grid-2">
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <h3 className="panel-title" style={{ marginBottom: 2 }}>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}><Database size={14} /> Dataset Clarity &amp; Cleaning Audit</span>
          </h3>
          {prov && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8 }}>
              <div className="card"><div style={{ fontSize: 10, color: "var(--text-subtle)" }}>INGESTED</div><div className="kpi-value" style={{ fontSize: 20 }}>{prov.cleaning_totals.ing}</div></div>
              <div className="card"><div style={{ fontSize: 10, color: "var(--text-subtle)" }}>IMPUTED</div><div className="kpi-value" style={{ fontSize: 20, color: "var(--cyan)" }}>{prov.cleaning_totals.imp}</div></div>
              <div className="card"><div style={{ fontSize: 10, color: "var(--text-subtle)" }}>DUPS COLLAPSED</div><div className="kpi-value" style={{ fontSize: 20, color: "var(--amber)" }}>{prov.cleaning_totals.dup}</div></div>
            </div>
          )}

          {/* Formatted Source Cards */}
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {prov?.dataset_sources.map((src, i) => {
              const splitBreakdown = src.split_breakdown as Array<{ source_split: string; cnt: number }> | undefined;
              if (splitBreakdown) {
                return (
                  <div key={i} className="card">
                    <div style={{ fontSize: 11, color: "var(--text-subtle)", marginBottom: 6, fontWeight: 600 }}>ACTIVE SPLIT BREAKDOWN</div>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      {splitBreakdown.map((sb) => (
                        <span key={sb.source_split} className="pill mono" style={{ fontSize: 11 }}>
                          {sb.source_split}: <strong>{sb.cnt}</strong>
                        </span>
                      ))}
                    </div>
                  </div>
                );
              }
              const sType = String(src.type || "");
              const badgeCls = sType.includes("synthetic") ? "ambiguous" : sType.includes("real") ? "known" : "unfamiliar";
              return (
                <div key={i} className="card" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10 }}>
                  <div>
                    <div style={{ fontSize: 12.5, fontWeight: 600 }}>{String(src.name || "Dataset")}</div>
                    <div className="mono" style={{ fontSize: 10.5, color: "var(--text-subtle)" }}>License: {String(src.license || "Open")}</div>
                  </div>
                  <span className={`pill mono ${badgeCls}`} style={{ fontSize: 9.5 }}>{sType.replace(/_/g, " ")}</span>
                </div>
              );
            })}
          </div>
        </div>

        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <h3 className="panel-title" style={{ marginBottom: 2 }}>
            <span>Non-Leaky Open-Set Benchmark</span>
            <button type="button" className="btn btn-primary" style={{ padding: "5px 10px", fontSize: 11.5 }} disabled={busy} onClick={handleRunEval}>
              <PlayCircle size={13} /> {busy ? "Evaluating..." : "Re-Run Eval"}
            </button>
          </h3>
          {latest ? (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              <MetricTile label="Known Macro-F1" value={latest.known_macro_f1} color="#10b981" />
              <MetricTile label="Open-Set Unknown AUROC" value={latest.ood_auroc} color="#06b6d4" />
              <MetricTile label="Noise Rejection Rate" value={latest.noise_rejection_rate} color="#10b981" />
              <MetricTile label="HDBSCAN Unseen NMI" value={latest.hdbscan_nmi_post_ssl} color="#a78bfa" />
              <MetricTile label="Cluster Silhouette" value={latest.silhouette_post_ssl} color="#06b6d4" />
              <MetricTile label="Audio-Only F1" value={latest.audio_only_f1} color="#10b981" />
              <MetricTile label="Zero-Shot Image-Only F1" value={latest.image_only_f1} color="#f59e0b" />
              <MetricTile label="Clean Multimodal F1" value={latest.clean_multimodal_f1} color="#10b981" />
            </div>
          ) : (
            <div className="card" style={{ fontSize: 12, color: "var(--text-muted)" }}>
              Click &quot;Re-Run Eval&quot; to compute live non-leaky metrics.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
