import { useEffect, useRef, useState } from "react";
import { RefreshCw, Link2 } from "lucide-react";
import { canopyApi } from "../api/client";
import type { DiscoveryClustersResponse } from "../types/canopy";

interface Props {
  onOpenObs: (obsId: string) => void;
}

export function DiscoveryClusters({ onOpenObs }: Props) {
  const [data, setData] = useState<DiscoveryClustersResponse | null>(null);
  const [runSsl, setRunSsl] = useState(false);
  const [busy, setBusy] = useState(false);
  const [hovered, setHovered] = useState<string | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const load = () => {
    canopyApi.getClusters().then(setData).catch(() => {});
  };

  useEffect(() => {
    load();
  }, []);

  const handleRecluster = async () => {
    setBusy(true);
    try {
      await canopyApi.recluster(runSsl, 2);
      load();
    } finally {
      setBusy(false);
    }
  };

  // Smooth Canvas rendering for "Uncharted Islands" 2D embedding constellation
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !data) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    ctx.fillStyle = "#070d10";
    ctx.fillRect(0, 0, W, H);

    // Grid lines
    ctx.strokeStyle = "rgba(30, 50, 60, 0.5)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 6; i++) {
      ctx.beginPath();
      ctx.moveTo((W * i) / 6, 0);
      ctx.lineTo((W * i) / 6, H);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, (H * i) / 6);
      ctx.lineTo(W, (H * i) / 6);
      ctx.stroke();
    }

    const pts = data.points;
    if (pts.length === 0) {
      ctx.fillStyle = "#8aa3b0";
      ctx.font = "13px sans-serif";
      ctx.fillText("No unfamiliar/unlabelled cluster points yet. Click Re-Cluster Discovery.", 24, H / 2);
      return;
    }

    const xs = pts.map((p) => p.umap_x);
    const ys = pts.map((p) => p.umap_y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs) + 1e-6;
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys) + 1e-6;

    const toPx = (x: number, y: number) => [
      42 + ((x - minX) / (maxX - minX)) * (W - 84),
      H - 38 - ((y - minY) / (maxY - minY)) * (H - 76),
    ];

    // Draw cross-modal cluster links first
    for (const lnk of data.cross_modal_links) {
      const ca = data.clusters.find((c) => c.cluster_id === lnk.audio_cluster_id);
      const cv = data.clusters.find((c) => c.cluster_id === lnk.vision_cluster_id);
      if (ca && cv) {
        const p1 = toPx(Number(ca.centroid_umap_x ?? 0), Number(ca.centroid_umap_y ?? 0));
        const p2 = toPx(Number(cv.centroid_umap_x ?? 0), Number(cv.centroid_umap_y ?? 0));
        ctx.save();
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(p1[0], p1[1]);
        ctx.lineTo(p2[0], p2[1]);
        ctx.stroke();
        ctx.restore();
      }
    }

    for (const pt of pts) {
      const [px, py] = toPx(pt.umap_x, pt.umap_y);
      const clu = data.clusters.find((c) => c.cluster_id === pt.cluster_id);
      const isArt = clu?.classification === "ENV_ARTEFACT";
      ctx.beginPath();
      ctx.arc(px, py, pt.obs_id === hovered ? 8 : 5.5, 0, Math.PI * 2);
      ctx.fillStyle = isArt ? "#64748b" : pt.gate_status === "UNFAMILIAR_BIOLOGICAL" ? "#06b6d4" : "#f59e0b";
      ctx.fill();
      if (pt.cluster_label) {
        ctx.fillStyle = "#e6f1f5";
        ctx.font = "10px monospace";
        ctx.fillText(pt.cluster_label, px + 7, py - 5);
      }
    }
  }, [data, hovered]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="panel" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
        <div>
          <strong style={{ fontSize: 15 }}>Uncharted Islands — Unknown Biological Clusters</strong>
          <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
            Projection: <span className="mono">{data?.projection_method ?? "UMAP"}</span> · PCA-32 + HDBSCAN density clustering + 4-check Artefact Filter
          </div>
        </div>
        <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, margin: 0, cursor: "pointer" }}>
            <input type="checkbox" checked={runSsl} onChange={(e) => setRunSsl(e.target.checked)} style={{ width: "auto" }} />
            Fit CPU InfoNCE SSL Adapter
          </label>
          <button type="button" className="btn btn-primary" disabled={busy} onClick={handleRecluster}>
            <RefreshCw size={14} /> {busy ? "Clustering..." : "Re-Cluster Discovery"}
          </button>
        </div>
      </div>

      <div className="grid-2">
        <div className="panel">
          <h3 className="panel-title">
            <span>2D Embedding Constellation</span>
            <span className="mono" style={{ fontSize: 11 }}>Cyan: Unknown Bio · Slate: Artefact · Dashed: Cross-Modal Link</span>
          </h3>
          <canvas
            ref={canvasRef}
            width={680}
            height={380}
            style={{ width: "100%", height: "auto", borderRadius: 8, border: "1px solid var(--border)" }}
          />
          {data && data.points.length > 0 && (
            <div style={{ marginTop: 8, display: "flex", gap: 6, flexWrap: "wrap" }}>
              {data.points.slice(0, 12).map((p) => (
                <button
                  key={p.obs_id}
                  type="button"
                  className="pill mono"
                  onMouseEnter={() => setHovered(p.obs_id)}
                  onMouseLeave={() => setHovered(null)}
                  onClick={() => onOpenObs(p.obs_id)}
                  style={{ cursor: "pointer" }}
                >
                  {p.obs_id} ({p.cluster_label || "noise"})
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <h3 className="panel-title">Discovered Clusters & Cross-Modal Links</h3>
          {data?.cross_modal_links.map((lnk) => (
            <div key={lnk.link_id} className="pill ambiguous" style={{ padding: "6px 10px", borderRadius: 8 }}>
              <Link2 size={14} /> Cross-Modal Link: {lnk.audio_cluster_id} ↔ {lnk.vision_cluster_id} ({lnk.co_occurrence_count} co-occurrences at {lnk.shared_sites.join(", ")})
            </div>
          ))}
          {(!data || data.clusters.length === 0) ? (
            <div className="card" style={{ fontSize: 12, color: "var(--text-muted)" }}>
              No clusters formed yet. Ingest unfamiliar observations or run Re-Cluster Discovery.
            </div>
          ) : (
            data.clusters.map((c) => (
              <div key={c.cluster_id} className="card" style={{ fontSize: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong>{c.cluster_label} · {c.modality_origin}</strong>
                  <span className={`pill ${c.classification === "BIOLOGICAL_CANDIDATE" ? "unfamiliar" : "noise"}`}>
                    {c.classification}
                  </span>
                </div>
                <p style={{ margin: "6px 0", color: "var(--text-muted)" }}>{c.summary_text}</p>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                  <span className="pill mono">Members: {c.member_count}</span>
                  <span className="pill mono">Sites: {c.site_spread}</span>
                  <span className="pill mono">Mean Priority: {c.mean_priority_score.toFixed(1)}</span>
                  {c.sample_obs_ids[0] && (
                    <button type="button" className="btn" style={{ padding: "3px 8px", fontSize: 11 }} onClick={() => onOpenObs(c.sample_obs_ids[0])}>
                      Inspect Sample
                    </button>
                  )}
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}

