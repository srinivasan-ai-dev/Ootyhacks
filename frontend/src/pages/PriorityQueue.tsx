import { useEffect, useMemo, useState } from "react";
import { RotateCcw, Sliders } from "lucide-react";
import { canopyApi } from "../api/client";
import { GateBadge } from "../components/GateBadge";
import type { ObservationSummary } from "../types/canopy";

interface Props {
  onOpenObs: (obsId: string) => void;
}

const DEFAULT_WEIGHTS = {
  n_novel: 0.30,
  r_cluster: 0.25,
  q_purity: 0.20,
  e_surprise: 0.15,
  c_endemic_conflict: 0.10,
};

const WEIGHT_META = [
  ["n_novel", "Novelty Distance", "#06b6d4"],
  ["r_cluster", "Cluster Recurrence", "#a78bfa"],
  ["q_purity", "Bio-Signal Purity", "#10b981"],
  ["e_surprise", "Ecological Surprise", "#f59e0b"],
  ["c_endemic_conflict", "Endemic / Threat", "#ef4444"],
] as const;

const PURE_DISCOVERY_WEIGHTS = {
  n_novel: 0.50,
  r_cluster: 0.25,
  q_purity: 0.15,
  e_surprise: 0.05,
  c_endemic_conflict: 0.05,
};

const CONSERVATION_WEIGHTS = {
  n_novel: 0.15,
  r_cluster: 0.10,
  q_purity: 0.15,
  e_surprise: 0.25,
  c_endemic_conflict: 0.35,
};

const weightsEqual = (a: typeof DEFAULT_WEIGHTS, b: typeof DEFAULT_WEIGHTS) =>
  Math.abs(a.n_novel - b.n_novel) < 1e-6 &&
  Math.abs(a.r_cluster - b.r_cluster) < 1e-6 &&
  Math.abs(a.q_purity - b.q_purity) < 1e-6 &&
  Math.abs(a.e_surprise - b.e_surprise) < 1e-6 &&
  Math.abs(a.c_endemic_conflict - b.c_endemic_conflict) < 1e-6;

export function PriorityQueue({ onOpenObs }: Props) {
  const [items, setItems] = useState<ObservationSummary[]>([]);
  const [totalCount, setTotalCount] = useState(0);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [gateFilter, setGateFilter] = useState("");
  const [weights, setWeights] = useState(DEFAULT_WEIGHTS);

  const load = (filter = gateFilter) => {
    setLoading(true);
    setErr(null);
    canopyApi
      .getObservations({ gate_status: filter || undefined, limit: 150 })
      .then((r) => {
        setItems(r.items);
        setTotalCount(r.total);
      })
      .catch((e) => setErr(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load(gateFilter);
  }, [gateFilter]);

  const rawSumW = Object.values(weights).reduce((a, b) => a + b, 0);
  const sumW = rawSumW || 1;
  const activePreset = weightsEqual(weights, PURE_DISCOVERY_WEIGHTS)
    ? "DISCOVERY"
    : weightsEqual(weights, CONSERVATION_WEIGHTS)
      ? "CONSERVATION"
      : weightsEqual(weights, DEFAULT_WEIGHTS)
        ? "BALANCED"
        : null;

  const rankedItems = useMemo(() => {
    return items
      .map((item) => {
        const pb = item.priority_breakdown;
        const parts = {
          n_novel: (weights.n_novel * (pb.n_novel ?? 0)) / sumW * 100,
          r_cluster: (weights.r_cluster * (pb.r_cluster ?? 0)) / sumW * 100,
          q_purity: (weights.q_purity * (pb.q_purity ?? 0)) / sumW * 100,
          e_surprise: (weights.e_surprise * (pb.e_surprise ?? 0)) / sumW * 100,
          c_endemic_conflict: (weights.c_endemic_conflict * (pb.c_endemic_conflict ?? 0)) / sumW * 100,
        };
        const dynamicScore = Object.values(parts).reduce((a, b) => a + b, 0);
        return { ...item, dynamicScore, parts };
      })
      .sort((a, b) => b.dynamicScore - a.dynamicScore);
  }, [items, weights, sumW]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="panel-title" style={{ marginBottom: 0 }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <Sliders size={14} color="#10b981" /> Interactive Scientific Priority Weights (Live Re-Ranking)
          </span>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <span className="pill mono" style={{ fontSize: 10.5 }}>
              Showing {rankedItems.length} of {totalCount}
            </span>
            <button
              type="button"
              className="btn"
              style={{
                padding: "4px 9px",
                fontSize: 11,
                borderColor: activePreset === "DISCOVERY" ? "var(--emerald)" : undefined,
                background: activePreset === "DISCOVERY" ? "var(--emerald-dim)" : undefined,
                color: activePreset === "DISCOVERY" ? "var(--emerald)" : undefined,
              }}
              onClick={() => setWeights(PURE_DISCOVERY_WEIGHTS)}
            >
              Pure Discovery
            </button>
            <button
              type="button"
              className="btn"
              style={{
                padding: "4px 9px",
                fontSize: 11,
                borderColor: activePreset === "CONSERVATION" ? "var(--amber)" : undefined,
                background: activePreset === "CONSERVATION" ? "var(--amber-dim)" : undefined,
                color: activePreset === "CONSERVATION" ? "var(--amber)" : undefined,
              }}
              onClick={() => setWeights(CONSERVATION_WEIGHTS)}
            >
              Conservation Alert
            </button>
            <button
              type="button"
              className="btn"
              style={{
                padding: "4px 9px",
                fontSize: 11,
                borderColor: activePreset === "BALANCED" ? "var(--cyan)" : undefined,
                background: activePreset === "BALANCED" ? "var(--cyan-dim)" : undefined,
                color: activePreset === "BALANCED" ? "var(--cyan)" : undefined,
              }}
              onClick={() => setWeights(DEFAULT_WEIGHTS)}
            >
              <RotateCcw size={11} /> Reset
            </button>
            <select value={gateFilter} onChange={(e) => setGateFilter(e.target.value)} style={{ width: 200, padding: "5px 8px" }}>
              <option value="">All 4 Gate Categories</option>
              <option value="UNFAMILIAR_BIOLOGICAL">Unfamiliar Biological</option>
              <option value="AMBIGUOUS">Ambiguous</option>
              <option value="KNOWN_SPECIES">Known Species</option>
              <option value="NOISE_ARTEFACT">Noise / Artefact</option>
            </select>
          </div>
        </div>

        {rawSumW === 0 && (
          <div className="pill threat" style={{ whiteSpace: "normal", borderRadius: 8 }}>
            All priority weights sum to 0 — scores default to 0.0 until at least one slider is raised.
          </div>
        )}

        <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 10 }}>
          {WEIGHT_META.map(([key, label, color]) => (
            <div key={key} className="card" style={{ borderTop: `2px solid ${color}` }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, marginBottom: 6 }}>
                <span>{label}</span>
                <span className="mono" style={{ color, fontWeight: 700 }}>{Math.round((weights[key] / sumW) * 100)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={weights[key]}
                onChange={(e) => setWeights((prev) => ({ ...prev, [key]: Number(e.target.value) }))}
              />
            </div>
          ))}
        </div>
      </div>

      <div className="panel" style={{ overflowX: "auto" }}>
        {loading && items.length === 0 ? (
          <div style={{ padding: 24, textAlign: "center", color: "var(--text-muted)" }}>Loading priority queue...</div>
        ) : err ? (
          <div style={{ padding: 24, textAlign: "center", display: "flex", flexDirection: "column", gap: 10, alignItems: "center" }}>
            <div className="pill threat" style={{ whiteSpace: "normal" }}>Failed to load priority queue: {err}</div>
            <button type="button" className="btn btn-primary" onClick={() => load(gateFilter)}>Retry</button>
          </div>
        ) : rankedItems.length === 0 ? (
          <div style={{ padding: 24, textAlign: "center", color: "var(--text-muted)" }}>No observations match the selected filter.</div>
        ) : (
        <table className="telemetry-table">
          <thead>
            <tr>
              <th>Rank</th>
              <th>Obs ID</th>
              <th>Site &amp; Elev</th>
              <th>Modality</th>
              <th>Gate Decision</th>
              <th>Species / Taxonomic Anchor</th>
              <th>Conf</th>
              <th style={{ width: 190 }}>Priority (0–100 Breakdown)</th>
            </tr>
          </thead>
          <tbody>
            {rankedItems.map((it, idx) => (
              <tr key={it.obs_id} style={{ cursor: "pointer" }} onClick={() => onOpenObs(it.obs_id)}>
                <td className="mono" style={{ color: idx < 3 ? "var(--amber)" : "var(--text-subtle)", fontWeight: idx < 3 ? 700 : 400 }}>#{idx + 1}</td>
                <td className="mono"><strong>{it.obs_id}</strong></td>
                <td style={{ fontSize: 12 }}>{it.site_id} · <span className="mono">{it.elevation_m}m</span></td>
                <td><span className="pill mono" style={{ fontSize: 10 }}>{it.modality_mode}</span></td>
                <td><GateBadge gate={it.gate_status} substatus={it.gate_substatus} /></td>
                <td style={{ maxWidth: 260, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{it.predicted_taxon || it.taxonomic_backoff_label || "—"}</td>
                <td className="mono">{(it.confidence * 100).toFixed(0)}%</td>
                <td>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <div style={{ flex: 1, height: 8, borderRadius: 999, background: "var(--bg-root)", border: "1px solid var(--border)", display: "flex", overflow: "hidden" }}>
                      {WEIGHT_META.map(([k, lbl, color]) => (
                        <div key={k} title={`${lbl}: +${it.parts[k].toFixed(1)}`} style={{ width: `${it.parts[k]}%`, background: color }} />
                      ))}
                    </div>
                    <span className="mono" style={{ width: 34, textAlign: "right", fontWeight: 700, color: it.dynamicScore >= 65 ? "var(--amber)" : "var(--emerald)" }}>
                      {it.dynamicScore.toFixed(1)}
                    </span>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        )}
      </div>
    </div>
  );
}
