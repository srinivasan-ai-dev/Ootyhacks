import { useEffect, useState } from "react";
import { canopyApi } from "../api/client";
import { GateBadge } from "../components/GateBadge";
import type { EcologicalAnalyticsResponse } from "../types/canopy";

interface Props {
  onOpenObs: (obsId: string) => void;
}

export function EcologicalTrends({ onOpenObs }: Props) {
  const [data, setData] = useState<EcologicalAnalyticsResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const load = () => {
    setErr(null);
    canopyApi
      .getEcologyAnalytics()
      .then(setData)
      .catch((e) => setErr(e instanceof Error ? e.message : String(e)));
  };

  useEffect(() => {
    load();
  }, []);

  if (!data) {
    return (
      <div className="panel" style={{ padding: 28, textAlign: "center", display: "flex", flexDirection: "column", gap: 10, alignItems: "center" }}>
        {err ? (
          <>
            <div className="pill threat" style={{ whiteSpace: "normal" }}>Failed to load ecological telemetry: {err}</div>
            <button type="button" className="btn btn-primary" onClick={load}>Retry</button>
          </>
        ) : (
          "Loading ecological telemetry..."
        )}
      </div>
    );
  }

  const maxBandTotal = Math.max(
    1,
    ...data.elevation_bands.map((b) => b.known_count + b.unfamiliar_count + b.ambiguous_count + b.noise_count)
  );
  const guilds = Array.from(new Set(data.diel_heatmap.map((d) => d.taxon_or_guild)));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="grid-4">
        <div className="panel">
          <div style={{ fontSize: 10.5, color: "var(--text-subtle)", fontWeight: 600 }}>TOTAL OBSERVATIONS</div>
          <div className="kpi-value">{data.total_observations}</div>
        </div>
        <div className="panel">
          <div style={{ fontSize: 10.5, color: "var(--emerald)", fontWeight: 600 }}>KNOWN SPECIES</div>
          <div className="kpi-value" style={{ color: "var(--emerald)" }}>{data.gate_counts.KNOWN_SPECIES ?? 0}</div>
        </div>
        <div className="panel">
          <div style={{ fontSize: 10.5, color: "var(--cyan)", fontWeight: 600 }}>UNFAMILIAR BIO</div>
          <div className="kpi-value" style={{ color: "var(--cyan)" }}>{data.gate_counts.UNFAMILIAR_BIOLOGICAL ?? 0}</div>
        </div>
        <div className="panel">
          <div style={{ fontSize: 10.5, color: "var(--text-muted)", fontWeight: 600 }}>NOISE FILTERED</div>
          <div className="kpi-value" style={{ color: "var(--text-muted)" }}>{data.gate_counts.NOISE_ARTEFACT ?? 0}</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="panel">
          <h3 className="panel-title">
            <span>Elevation Gradient Breakdown (Stacked)</span>
            <span className="mono" style={{ fontSize: 10, display: "flex", gap: 8 }}>
              <span style={{ color: "var(--emerald)" }}>■ Known</span>
              <span style={{ color: "var(--cyan)" }}>■ Unknown</span>
              <span style={{ color: "var(--amber)" }}>■ Ambig</span>
              <span style={{ color: "#64748b" }}>■ Noise</span>
            </span>
          </h3>
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {data.elevation_bands.map((b) => {
              const tot = b.known_count + b.unfamiliar_count + b.ambiguous_count + b.noise_count;
              const wPct = (cnt: number) => `${(cnt / maxBandTotal) * 100}%`;
              return (
                <div key={b.band_label} className="card" style={{ fontSize: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                    <strong className="mono">{b.band_label}</strong>
                    <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                      Richness {b.species_richness} · Total {tot}
                    </span>
                  </div>
                  <div style={{ display: "flex", height: 14, borderRadius: 999, overflow: "hidden", background: "var(--bg-root)", border: "1px solid var(--border)" }} title={`Known ${b.known_count} · Unknown ${b.unfamiliar_count} · Ambig ${b.ambiguous_count} · Noise ${b.noise_count} (total ${tot})`}>
                    <div style={{ width: wPct(b.known_count), background: "var(--emerald)" }} />
                    <div style={{ width: wPct(b.unfamiliar_count), background: "var(--cyan)" }} />
                    <div style={{ width: wPct(b.ambiguous_count), background: "var(--amber)" }} />
                    <div style={{ width: wPct(b.noise_count), background: "#475569" }} />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="panel" style={{ overflowX: "auto" }}>
          <h3 className="panel-title">Sensor Sites Telemetry</h3>
          <table className="telemetry-table">
            <thead>
              <tr>
                <th>Site</th>
                <th>Elev</th>
                <th>Obs</th>
                <th>Unfam</th>
                <th>Mean NDSI</th>
                <th>Threats</th>
              </tr>
            </thead>
            <tbody>
              {data.site_metrics.map((s) => (
                <tr key={s.site_id}>
                  <td><strong>{s.site_name}</strong><div className="mono" style={{ fontSize: 10, color: "var(--text-subtle)" }}>{s.site_id}</div></td>
                  <td className="mono">{s.elevation_m}m</td>
                  <td className="mono">{s.total_obs}</td>
                  <td className="mono" style={{ color: "var(--cyan)", fontWeight: 600 }}>{s.unfamiliar_count}</td>
                  <td className="mono">
                    {s.mean_ndsi == null ? "—" : (
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <span>{s.mean_ndsi.toFixed(2)}</span>
                        <div style={{ width: 38, height: 5, background: "var(--bg-root)", borderRadius: 99, overflow: "hidden" }}>
                          <div style={{ width: `${Math.max(0, Math.min(100, (s.mean_ndsi + 1) * 50))}%`, height: "100%", background: s.mean_ndsi >= 0 ? "var(--emerald)" : "var(--amber)" }} />
                        </div>
                      </div>
                    )}
                  </td>
                  <td>
                    {s.threat_alerts > 0 ? (
                      <span className="pill threat pulse-threat mono" style={{ fontSize: 10 }}>{s.threat_alerts}</span>
                    ) : (
                      <span className="mono" style={{ color: "var(--text-subtle)" }}>0</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 24-Hour Diel Activity Matrix with Axis Labels & Shading */}
      <div className="panel">
        <h3 className="panel-title">
          <span>24-Hour Diel Activity Matrix (UTC Hour vs Taxon / Guild)</span>
          <span className="mono" style={{ fontSize: 10.5 }}>
            {data.diel_heatmap.length} active slots · Intensity: 1 → 4+ obs
          </span>
        </h3>
        {data.diel_heatmap.length === 0 ? (
          <div className="card" style={{ fontSize: 12, color: "var(--text-muted)" }}>No diel biological events logged yet.</div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 5, overflowX: "auto" }}>
            {/* Hour axis header */}
            <div style={{ display: "grid", gridTemplateColumns: "230px repeat(24, minmax(22px, 1fr))", gap: 2, fontSize: 9.5, color: "var(--text-subtle)" }} className="mono">
              <span>TAXON / GUILD</span>
              {Array.from({ length: 24 }, (_, h) => (
                <span key={h} style={{ textAlign: "center" }}>{h % 3 === 0 ? String(h).padStart(2, "0") : ""}</span>
              ))}
            </div>
            {guilds.map((guild) => {
              const hourMap = new Map(
                data.diel_heatmap.filter((d) => d.taxon_or_guild === guild).map((d) => [d.hour, d.count])
              );
              return (
                <div key={guild} style={{ display: "grid", gridTemplateColumns: "230px repeat(24, minmax(22px, 1fr))", gap: 2, alignItems: "center", fontSize: 11.5 }}>
                  <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", paddingRight: 8 }}>{guild}</span>
                  {Array.from({ length: 24 }, (_, h) => {
                    const cnt = hourMap.get(h) ?? 0;
                    const isNight = h < 6 || h >= 19;
                    return (
                      <div
                        key={h}
                        title={`${guild} @ ${String(h).padStart(2, "0")}:00 UTC — ${cnt} obs`}
                        className="mono"
                        style={{
                          height: 18,
                          borderRadius: 3,
                          background: cnt > 0 ? `rgba(16, 185, 129, ${Math.min(1, 0.36 + cnt * 0.22)})` : isNight ? "rgba(15, 25, 36, 0.72)" : "rgba(30, 50, 60, 0.35)",
                          border: cnt > 0 ? "1px solid rgba(16, 185, 129, 0.5)" : "1px solid rgba(30, 50, 60, 0.35)",
                          textAlign: "center",
                          fontSize: 9.5,
                          lineHeight: "16px",
                          color: cnt > 0 ? "#03150e" : "transparent",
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

      <div className="panel" style={{ overflowX: "auto" }}>
        <h3 className="panel-title">Ecological Anomaly &amp; Priority Feed</h3>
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
