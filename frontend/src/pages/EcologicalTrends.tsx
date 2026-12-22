import { useEffect, useState } from "react";
import { canopyApi } from "../api/client";
import { GateBadge } from "../components/GateBadge";
import type { EcologicalAnalyticsResponse } from "../types/canopy";

interface Props {
  onOpenObs: (obsId: string) => void;
}

export function EcologicalTrends({ onOpenObs }: Props) {
  const [data, setData] = useState<EcologicalAnalyticsResponse | null>(null);

  useEffect(() => {
    canopyApi.getEcologyAnalytics().then(setData).catch(() => {});
  }, []);

  if (!data) {
    return <div className="panel">Loading ecological telemetry...</div>;
  }

  const maxBandTotal = Math.max(
    1,
    ...data.elevation_bands.map((b) => b.known_count + b.unfamiliar_count + b.ambiguous_count + b.noise_count)
  );

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="grid-4">
        <div className="panel">
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>TOTAL OBSERVATIONS</div>
          <div className="mono" style={{ fontSize: 26, fontWeight: 700 }}>{data.total_observations}</div>
        </div>
        <div className="panel">
          <div style={{ fontSize: 11, color: "var(--emerald)" }}>KNOWN SPECIES</div>
          <div className="mono" style={{ fontSize: 26, fontWeight: 700 }}>{data.gate_counts.KNOWN_SPECIES ?? 0}</div>
        </div>
        <div className="panel">
          <div style={{ fontSize: 11, color: "var(--cyan)" }}>UNFAMILIAR BIO</div>
          <div className="mono" style={{ fontSize: 26, fontWeight: 700 }}>{data.gate_counts.UNFAMILIAR_BIOLOGICAL ?? 0}</div>
        </div>
        <div className="panel">
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>NOISE FILTERED</div>
          <div className="mono" style={{ fontSize: 26, fontWeight: 700 }}>{data.gate_counts.NOISE_ARTEFACT ?? 0}</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="panel">
          <h3 className="panel-title">Elevation Gradient Biodiversity & Novelty</h3>
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {data.elevation_bands.map((b) => {
              const tot = b.known_count + b.unfamiliar_count + b.ambiguous_count + b.noise_count;
              return (
                <div key={b.band_label} className="card" style={{ fontSize: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                    <strong>{b.band_label}</strong>
                    <span className="mono">Known {b.known_count} · Unknown {b.unfamiliar_count} · Richness {b.species_richness}</span>
                  </div>
                  <div className="metric-bar-bg">
                    <div
                      className="metric-bar-fill"
                      style={{
                        width: `${(tot / maxBandTotal) * 100}%`,
                        background: "linear-gradient(90deg, var(--emerald), var(--cyan))",
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="panel">
          <h3 className="panel-title">Sensor Sites Telemetry</h3>
          <table className="telemetry-table">
            <thead>
              <tr>
                <th>Site</th>
                <th>Elev</th>
                <th>Obs</th>
                <th>Unfamiliar</th>
                <th>Mean NDSI</th>
                <th>Threats</th>
              </tr>
            </thead>
            <tbody>
              {data.site_metrics.map((s) => (
                <tr key={s.site_id}>
                  <td><strong>{s.site_name}</strong><div className="mono" style={{ fontSize: 10, color: "var(--text-muted)" }}>{s.site_id}</div></td>
                  <td className="mono">{s.elevation_m}m</td>
                  <td className="mono">{s.total_obs}</td>
                  <td className="mono" style={{ color: "var(--cyan)" }}>{s.unfamiliar_count}</td>
                  <td className="mono">{s.mean_ndsi ?? "—"}</td>
                  <td className="mono" style={{ color: s.threat_alerts > 0 ? "var(--crimson)" : "var(--text-muted)" }}>{s.threat_alerts}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="panel">
        <h3 className="panel-title">
          <span>24-Hour Diel Activity Matrix (UTC Hour vs Taxon / Guild)</span>
          <span className="mono" style={{ fontSize: 11 }}>{data.diel_heatmap.length} active slots</span>
        </h3>
        {data.diel_heatmap.length === 0 ? (
          <div className="card" style={{ fontSize: 12, color: "var(--text-muted)" }}>No diel biological events logged yet.</div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {Array.from(new Set(data.diel_heatmap.map((d) => d.taxon_or_guild))).slice(0, 10).map((guild) => {
              const hourMap = new Map(
                data.diel_heatmap.filter((d) => d.taxon_or_guild === guild).map((d) => [d.hour, d.count])
              );
              return (
                <div key={guild} style={{ display: "grid", gridTemplateColumns: "220px repeat(24, 1fr)", gap: 2, alignItems: "center", fontSize: 11 }}>
                  <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", paddingRight: 8 }}>{guild}</span>
                  {Array.from({ length: 24 }, (_, h) => {
                    const cnt = hourMap.get(h) ?? 0;
                    return (
                      <div
                        key={h}
                        title={`${guild} @ ${String(h).padStart(2, "0")}:00 UTC — ${cnt} obs`}
                        style={{
                          height: 16,
                          borderRadius: 3,
                          background: cnt > 0 ? `rgba(16, 185, 129, ${Math.min(1, 0.35 + cnt * 0.25)})` : "rgba(30, 50, 60, 0.35)",
                          textAlign: "center",
                          fontSize: 9,
                          lineHeight: "16px",
                          color: cnt > 0 ? "#061014" : "transparent",
                          fontWeight: 700,
                        }}
                      >
                        {cnt > 0 ? cnt : ""}
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="panel">
        <h3 className="panel-title">Ecological Anomaly & Priority Feed</h3>
        <table className="telemetry-table">
          <thead>
            <tr>
              <th>Obs ID</th>
              <th>Site</th>
              <th>Gate Status</th>
              <th>Taxon / Backoff</th>
              <th>Eco Plausibility</th>
              <th>Priority</th>
            </tr>
          </thead>
          <tbody>
            {data.anomalies.map((a) => (
              <tr key={a.obs_id} style={{ cursor: "pointer" }} onClick={() => onOpenObs(a.obs_id)}>
                <td className="mono">{a.obs_id}</td>
                <td>{a.site_id} ({a.elevation_m}m)</td>
                <td><GateBadge gate={a.gate_status} substatus={a.gate_substatus} /></td>
                <td>{a.predicted_taxon || a.taxonomic_backoff_label || "—"}</td>
                <td className="mono">{(a.eco_plausibility * 100).toFixed(0)}%</td>
                <td className="mono" style={{ fontWeight: 700, color: "var(--amber)" }}>{a.priority_score.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

