import { useEffect, useMemo, useState } from "react";
import { Sliders } from "lucide-react";
import { canopyApi } from "../api/client";
import { GateBadge } from "../components/GateBadge";
import type { ObservationSummary } from "../types/canopy";

interface Props {
  onOpenObs: (obsId: string) => void;
}

export function PriorityQueue({ onOpenObs }: Props) {
  const [items, setItems] = useState<ObservationSummary[]>([]);
  const [gateFilter, setGateFilter] = useState("");
  const [weights, setWeights] = useState({
    n_novel: 0.30,
    r_cluster: 0.25,
    q_purity: 0.20,
    e_surprise: 0.15,
    c_endemic_conflict: 0.10,
  });

  useEffect(() => {
    canopyApi.getObservations({ gate_status: gateFilter || undefined, limit: 150 })
      .then((r) => setItems(r.items))
      .catch(() => {});
  }, [gateFilter]);

  const rankedItems = useMemo(() => {
    const sumW = Object.values(weights).reduce((a, b) => a + b, 0) || 1;
    return items
      .map((item) => {
        const pb = item.priority_breakdown;
        const dynamicScore =
          100 *
          ((weights.n_novel * (pb.n_novel ?? 0) +
            weights.r_cluster * (pb.r_cluster ?? 0) +
            weights.q_purity * (pb.q_purity ?? 0) +
            weights.e_surprise * (pb.e_surprise ?? 0) +
            weights.c_endemic_conflict * (pb.c_endemic_conflict ?? 0)) /
            sumW);
        return { ...item, dynamicScore };
      })
      .sort((a, b) => b.dynamicScore - a.dynamicScore);
  }, [items, weights]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Interactive Judge / Ecologist Priority Weight Sliders */}
      <div className="panel">
        <h3 className="panel-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <Sliders size={14} /> Interactive Scientific Priority Weights (Live Re-Ranking)
          </span>
          <select value={gateFilter} onChange={(e) => setGateFilter(e.target.value)} style={{ width: 220 }}>
            <option value="">All 4 Gate Categories</option>
            <option value="UNFAMILIAR_BIOLOGICAL">Unfamiliar Biological</option>
            <option value="AMBIGUOUS">Ambiguous</option>
            <option value="KNOWN_SPECIES">Known Species</option>
            <option value="NOISE_ARTEFACT">Noise / Artefact</option>
          </select>
        </h3>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 12 }}>
          {(
            [
              ["n_novel", "Novelty Distance"],
              ["r_cluster", "Cluster Recurrence"],
              ["q_purity", "Bio-Signal Purity"],
              ["e_surprise", "Ecological Surprise"],
              ["c_endemic_conflict", "Endemic / Threat"],
            ] as const
          ).map(([key, label]) => (
            <div key={key} className="card">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                <span>{label}</span>
                <span className="mono">{weights[key].toFixed(2)}</span>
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

      <div className="panel">
        <table className="telemetry-table">
          <thead>
            <tr>
              <th>Rank</th>
              <th>Obs ID</th>
              <th>Site & Elev</th>
              <th>Modality</th>
              <th>Gate Decision</th>
              <th>Species / Taxonomic Anchor</th>
              <th>Confidence</th>
              <th>Priority (0-100)</th>
            </tr>
          </thead>
          <tbody>
            {rankedItems.map((it, idx) => (
              <tr key={it.obs_id} style={{ cursor: "pointer" }} onClick={() => onOpenObs(it.obs_id)}>
                <td className="mono">#{idx + 1}</td>
                <td className="mono">{it.obs_id}</td>
                <td>{it.site_id} · {it.elevation_m}m</td>
                <td><span className="pill mono">{it.modality_mode}</span></td>
                <td><GateBadge gate={it.gate_status} substatus={it.gate_substatus} /></td>
                <td>{it.predicted_taxon || it.taxonomic_backoff_label || "—"}</td>
                <td className="mono">{(it.confidence * 100).toFixed(0)}%</td>
                <td className="mono" style={{ fontWeight: 700, color: it.dynamicScore >= 65 ? "var(--amber)" : "var(--emerald)" }}>
                  {it.dynamicScore.toFixed(1)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

