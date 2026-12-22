import { useEffect, useState } from "react";
import { Award, PlayCircle } from "lucide-react";
import { canopyApi } from "../api/client";
import type { BenchmarkHistoryResponse, ProvenanceResponse } from "../types/canopy";

export function ProvenanceEval() {
  const [prov, setProv] = useState<ProvenanceResponse | null>(null);
  const [bench, setBench] = useState<BenchmarkHistoryResponse | null>(null);
  const [busy, setBusy] = useState(false);

  const load = () => {
    canopyApi.getProvenance().then(setProv).catch(() => {});
    canopyApi.getEvalResults().then(setBench).catch(() => {});
  };

  useEffect(() => {
    load();
  }, []);

  const handleRunEval = async () => {
    setBusy(true);
    try {
      await canopyApi.runEval();
      load();
    } finally {
      setBusy(false);
    }
  };

  const latest = bench?.latest;
  const fmt = (v?: number | null) => (v == null ? "N/A" : v.toFixed(4));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Adaption AI 5-Pillar Receipts */}
      <div className="panel">
        <h3 className="panel-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <Award size={15} color="#10b981" /> Adaption AI Utilization Scorecard (Immutable Receipts)
          </span>
          <span className="mono" style={{ fontSize: 11 }}>data/adaption_receipts/*.json</span>
        </h3>
        {(!prov || prov.adaption_runs.length === 0) ? (
          <div className="card" style={{ fontSize: 12, color: "var(--text-muted)" }}>
            No Adaption API runs recorded yet. Execute Phase 1-4 Adaption scripts to populate immutable before/after receipts.
          </div>
        ) : (
          <table className="telemetry-table">
            <thead>
              <tr>
                <th>Run Type</th>
                <th>Purpose</th>
                <th>Rows</th>
                <th>Score Before → After</th>
                <th>Improvement</th>
                <th>Win Rate / Grade</th>
              </tr>
            </thead>
            <tbody>
              {prov.adaption_runs.map((r) => (
                <tr key={r.run_id}>
                  <td><span className="pill known mono">{r.run_type}</span></td>
                  <td>{r.purpose}</td>
                  <td className="mono">{r.row_count}</td>
                  <td className="mono">
                    {r.score_before != null ? `${r.score_before.toFixed(2)} → ${r.score_after?.toFixed(2)}` : r.base_model || "—"}
                  </td>
                  <td className="mono" style={{ color: "var(--emerald)", fontWeight: 700 }}>
                    {r.improvement_percent != null ? `+${r.improvement_percent.toFixed(1)}%` : "—"}
                  </td>
                  <td className="mono">
                    {r.achieved_win_rate != null
                      ? `Win ${(r.achieved_win_rate * 100).toFixed(1)}%`
                      : r.grade_after
                        ? `${r.grade_before} → ${r.grade_after}`
                        : "Logged"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* Data Cleaning + Non-Leaky Benchmark */}
      <div className="grid-2">
        <div className="panel">
          <h3 className="panel-title">Dataset Clarity & Cleaning Audit</h3>
          {prov && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8, marginBottom: 10 }}>
              <div className="card"><div style={{ fontSize: 10, color: "var(--text-muted)" }}>INGESTED</div><div className="mono" style={{ fontSize: 18 }}>{prov.cleaning_totals.ing}</div></div>
              <div className="card"><div style={{ fontSize: 10, color: "var(--text-muted)" }}>FIELDS IMPUTED</div><div className="mono" style={{ fontSize: 18 }}>{prov.cleaning_totals.imp}</div></div>
              <div className="card"><div style={{ fontSize: 10, color: "var(--text-muted)" }}>DUPS COLLAPSED</div><div className="mono" style={{ fontSize: 18 }}>{prov.cleaning_totals.dup}</div></div>
            </div>
          )}
          {prov?.dataset_sources.map((src, i) => (
            <div key={i} className="card" style={{ fontSize: 12, marginBottom: 6 }}>
              {JSON.stringify(src)}
            </div>
          ))}
        </div>

        <div className="panel">
          <h3 className="panel-title">
            <span>Non-Leaky Open-Set Benchmark</span>
            <button type="button" className="btn btn-primary" disabled={busy} onClick={handleRunEval}>
              <PlayCircle size={14} /> {busy ? "Evaluating..." : "Run Evaluation Suite"}
            </button>
          </h3>
          {latest ? (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, fontSize: 12 }}>
              <div className="card"><div>Known Macro-F1</div><strong className="mono" style={{ fontSize: 18 }}>{fmt(latest.known_macro_f1)}</strong></div>
              <div className="card"><div>Unknown AUROC</div><strong className="mono" style={{ fontSize: 18 }}>{fmt(latest.ood_auroc)}</strong></div>
              <div className="card"><div>Noise Rejection</div><strong className="mono" style={{ fontSize: 18 }}>{fmt(latest.noise_rejection_rate)}</strong></div>
              <div className="card"><div>HDBSCAN NMI</div><strong className="mono" style={{ fontSize: 18 }}>{fmt(latest.hdbscan_nmi_post_ssl)}</strong></div>
              <div className="card"><div>Clean Multimodal F1</div><strong className="mono">{fmt(latest.clean_multimodal_f1)}</strong></div>
              <div className="card"><div>Audio-Only / Image-Only</div><strong className="mono">{fmt(latest.audio_only_f1)} / {fmt(latest.image_only_f1)}</strong></div>
            </div>
          ) : (
            <div className="card" style={{ fontSize: 12, color: "var(--text-muted)" }}>
              Click &quot;Run Evaluation Suite&quot; to compute live non-leaky metrics on held-out unseen species and noise splits.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

