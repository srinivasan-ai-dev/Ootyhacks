import React, { useEffect, useRef, useState } from "react";
import { Link2, RefreshCw, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { canopyApi } from "../api/client";
import type { DiscoveryClustersResponse } from "../types/canopy";

interface Props {
  onOpenObs: (obsId: string) => void;
}

type Pt = DiscoveryClustersResponse["points"][number];

export function DiscoveryClusters({ onOpenObs }: Props) {
  const [data, setData] = useState<DiscoveryClustersResponse | null>(null);
  const [runSsl, setRunSsl] = useState(false);
  const [busy, setBusy] = useState(false);
  const [hoveredPt, setHoveredPt] = useState<{ pt: Pt; x: number; y: number } | null>(null);
  const [selectedClusterId, setSelectedClusterId] = useState<string | null>(null);

  // Pan & Zoom state
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const dragRef = useRef<{ active: boolean; sx: number; sy: number; ox: number; oy: number }>({
    active: false, sx: 0, sy: 0, ox: 0, oy: 0,
  });
  const screenPtsRef = useRef<Array<{ pt: Pt; sx: number; sy: number }>>([]);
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

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !data) return;
    const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
    const rect = canvas.getBoundingClientRect();
    const W = Math.max(480, Math.round(rect.width || 760));
    const H = 460;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    // Background + subtle grid
    ctx.fillStyle = "#060c0f";
    ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = "rgba(30, 50, 60, 0.45)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 8; i++) {
      ctx.beginPath(); ctx.moveTo((W * i) / 8, 0); ctx.lineTo((W * i) / 8, H); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, (H * i) / 8); ctx.lineTo(W, (H * i) / 8); ctx.stroke();
    }

    const pts = data.points;
    if (pts.length === 0) {
      ctx.fillStyle = "#8aa3b0";
      ctx.font = "13px sans-serif";
      ctx.fillText("No unfamiliar/unlabelled cluster points yet. Click Re-Cluster Discovery.", 28, H / 2);
      return;
    }

    const xs = pts.map((p) => p.umap_x);
    const ys = pts.map((p) => p.umap_y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs) + 1e-6;
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys) + 1e-6;

    const toPx = (x: number, y: number): [number, number] => {
      const bx = 56 + ((x - minX) / (maxX - minX)) * (W - 112);
      const by = H - 52 - ((y - minY) / (maxY - minY)) * (H - 104);
      return [
        (bx - W / 2) * zoom + W / 2 + pan.x,
        (by - H / 2) * zoom + H / 2 + pan.y,
      ];
    };

    // Draw soft halo rings around each discovered cluster
    for (const clu of data.clusters) {
      const members = pts.filter((p) => p.cluster_id === clu.cluster_id);
      if (members.length === 0) continue;
      const mCoords = members.map((m) => toPx(m.umap_x, m.umap_y));
      const cx = mCoords.reduce((a, b) => a + b[0], 0) / mCoords.length;
      const cy = mCoords.reduce((a, b) => a + b[1], 0) / mCoords.length;
      const maxR = Math.max(26, ...mCoords.map((p) => Math.hypot(p[0] - cx, p[1] - cy))) + 18;
      const isArt = clu.classification === "ENV_ARTEFACT";
      const isSel = selectedClusterId === clu.cluster_id;

      const grad = ctx.createRadialGradient(cx, cy, maxR * 0.2, cx, cy, maxR);
      grad.addColorStop(0, isArt ? "rgba(100,116,139,0.14)" : "rgba(6,182,212,0.16)");
      grad.addColorStop(1, "rgba(6,182,212,0.01)");
      ctx.beginPath();
      ctx.arc(cx, cy, maxR, 0, Math.PI * 2);
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.strokeStyle = isSel ? "#10b981" : isArt ? "rgba(100,116,139,0.45)" : "rgba(6,182,212,0.38)";
      ctx.lineWidth = isSel ? 2 : 1;
      ctx.setLineDash([4, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = isSel ? "#10b981" : isArt ? "#94a3b8" : "#67e8f9";
      ctx.font = "bold 11px ui-monospace, monospace";
      ctx.fillText(`${clu.cluster_label} · ${clu.member_count} obs`, cx - 28, cy - maxR - 6);
    }

    // Draw cross-modal links
    for (const lnk of data.cross_modal_links) {
      const ca = data.clusters.find((c) => c.cluster_id === lnk.audio_cluster_id);
      const cv = data.clusters.find((c) => c.cluster_id === lnk.vision_cluster_id);
      if (ca && cv) {
        const p1 = toPx(Number(ca.centroid_umap_x ?? 0), Number(ca.centroid_umap_y ?? 0));
        const p2 = toPx(Number(cv.centroid_umap_x ?? 0), Number(cv.centroid_umap_y ?? 0));
        ctx.save();
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
        ctx.restore();
      }
    }

    // Draw dots & record hit targets
    const hitList: Array<{ pt: Pt; sx: number; sy: number }> = [];
    for (const pt of pts) {
      const [px, py] = toPx(pt.umap_x, pt.umap_y);
      hitList.push({ pt, sx: px, sy: py });
      const clu = data.clusters.find((c) => c.cluster_id === pt.cluster_id);
      const isArt = clu?.classification === "ENV_ARTEFACT";
      const isHov = hoveredPt?.pt.obs_id === pt.obs_id;
      const faded = selectedClusterId !== null && pt.cluster_id !== selectedClusterId;

      ctx.globalAlpha = faded ? 0.28 : 1;
      if (isHov) {
        ctx.beginPath();
        ctx.arc(px, py, 13, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(16, 185, 129, 0.2)";
        ctx.fill();
      }
      ctx.beginPath();
      ctx.arc(px, py, isHov ? 7.5 : 5.5, 0, Math.PI * 2);
      ctx.fillStyle = isArt ? "#64748b" : pt.gate_status === "UNFAMILIAR_BIOLOGICAL" ? "#06b6d4" : "#f59e0b";
      ctx.fill();
      ctx.lineWidth = isHov ? 2 : 1;
      ctx.strokeStyle = "#060c0f";
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
    screenPtsRef.current = hitList;
  }, [data, hoveredPt, selectedClusterId, zoom, pan]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (dragRef.current.active) {
      setPan({ x: dragRef.current.ox + (mx - dragRef.current.sx), y: dragRef.current.oy + (my - dragRef.current.sy) });
      return;
    }
    let best: { pt: Pt; x: number; y: number; d: number } | null = null;
    for (const item of screenPtsRef.current) {
      const d = Math.hypot(item.sx - mx, item.sy - my);
      if (d <= 14 && (!best || d < best.d)) best = { pt: item.pt, x: item.sx, y: item.sy, d };
    }
    setHoveredPt(best ? { pt: best.pt, x: best.x, y: best.y } : null);
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    dragRef.current = { active: true, sx: e.clientX - rect.left, sy: e.clientY - rect.top, ox: pan.x, oy: pan.y };
  };

  const handleClick = () => {
    if (hoveredPt) onOpenObs(hoveredPt.pt.obs_id);
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.14 : 0.88;
    setZoom((z) => Math.max(0.6, Math.min(4.0, z * factor)));
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="panel" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
        <div>
          <h2 className="font-display" style={{ margin: 0, fontSize: 18 }}>Uncharted Islands — Unknown Biological Clusters</h2>
          <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
            Projection: <span className="mono">{data?.projection_method ?? "UMAP"}</span> · PCA-32 + HDBSCAN density clustering + 4-check Artefact Filter · Scroll to zoom, drag to pan, click dot to inspect
          </div>
        </div>
        <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, margin: 0, cursor: "pointer" }}>
            <input type="checkbox" checked={runSsl} onChange={(e) => setRunSsl(e.target.checked)} style={{ width: "auto" }} />
            Fit CPU InfoNCE SSL Adapter
          </label>
          <button type="button" className="btn btn-primary" disabled={busy} onClick={handleRecluster}>
            <RefreshCw size={13} /> {busy ? "Clustering..." : "Re-Cluster"}
          </button>
        </div>
      </div>

      <div className="triage-split">
        <div className="panel">
          <h3 className="panel-title">
            <span>2D Embedding Constellation (HiDPI Canvas)</span>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              <button type="button" className="btn" style={{ padding: "3px 7px" }} onClick={() => setZoom((z) => Math.min(4, z * 1.2))} title="Zoom in"><ZoomIn size={13} /></button>
              <button type="button" className="btn" style={{ padding: "3px 7px" }} onClick={() => setZoom((z) => Math.max(0.6, z / 1.2))} title="Zoom out"><ZoomOut size={13} /></button>
              <button type="button" className="btn" style={{ padding: "3px 7px" }} onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); setSelectedClusterId(null); }} title="Reset view"><RotateCcw size={13} /></button>
            </div>
          </h3>
          <div style={{ position: "relative" }}>
            <canvas
              ref={canvasRef}
              onMouseMove={handleMouseMove}
              onMouseDown={handleMouseDown}
              onMouseUp={() => { dragRef.current.active = false; }}
              onMouseLeave={() => { dragRef.current.active = false; setHoveredPt(null); }}
              onClick={handleClick}
              onWheel={handleWheel}
              style={{ width: "100%", height: 460, display: "block", borderRadius: 10, border: "1px solid var(--border-strong)", cursor: hoveredPt ? "pointer" : "grab" }}
            />
            {hoveredPt && (
              <div
                style={{
                  position: "absolute",
                  left: Math.min(hoveredPt.x + 14, 520),
                  top: Math.max(8, hoveredPt.y - 68),
                  background: "rgba(6, 11, 14, 0.94)",
                  border: "1px solid var(--emerald)",
                  borderRadius: 8,
                  padding: "7px 10px",
                  fontSize: 11,
                  pointerEvents: "none",
                  boxShadow: "0 8px 24px rgba(0,0,0,0.45)",
                }}
              >
                <div className="mono" style={{ fontWeight: 700, color: "var(--emerald)" }}>{hoveredPt.pt.obs_id}</div>
                <div style={{ color: "var(--text-muted)" }}>{hoveredPt.pt.site_id} · {hoveredPt.pt.modality_mode}</div>
                <div className="mono">Priority: {hoveredPt.pt.priority_score.toFixed(1)} · Click to inspect</div>
              </div>
            )}
          </div>
          <div style={{ display: "flex", gap: 14, marginTop: 10, fontSize: 11, color: "var(--text-muted)" }} className="mono">
            <span><span style={{ color: "#06b6d4" }}>●</span> Unknown Bio Candidate</span>
            <span><span style={{ color: "#f59e0b" }}>●</span> Ambiguous / Cross-Modal</span>
            <span><span style={{ color: "#64748b" }}>●</span> Env Artefact</span>
          </div>
        </div>

        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <h3 className="panel-title">
            <span>Discovered Clusters ({data?.clusters.length ?? 0})</span>
            {selectedClusterId && (
              <button type="button" className="btn" style={{ padding: "2px 8px", fontSize: 10.5 }} onClick={() => setSelectedClusterId(null)}>
                Show All
              </button>
            )}
          </h3>
          {data?.cross_modal_links.map((lnk) => (
            <div key={lnk.link_id} className="pill ambiguous" style={{ padding: "7px 10px", borderRadius: 8, whiteSpace: "normal" }}>
              <Link2 size={14} /> Cross-Modal Link: {lnk.audio_cluster_id} ↔ {lnk.vision_cluster_id} ({lnk.co_occurrence_count} co-occurrences at {lnk.shared_sites.join(", ")})
            </div>
          ))}
          {(!data || data.clusters.length === 0) ? (
            <div className="card" style={{ fontSize: 12, color: "var(--text-muted)" }}>
              No clusters formed yet. Click Re-Cluster to run PCA-32 + HDBSCAN discovery.
            </div>
          ) : (
            data.clusters.map((c) => {
              const isSel = selectedClusterId === c.cluster_id;
              return (
                <div
                  key={c.cluster_id}
                  className="card"
                  style={{
                    fontSize: 12,
                    cursor: "pointer",
                    borderColor: isSel ? "var(--emerald)" : undefined,
                    background: isSel ? "rgba(16,185,129,0.06)" : undefined,
                  }}
                  onClick={() => setSelectedClusterId(isSel ? null : c.cluster_id)}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                    <strong className="font-display" style={{ fontSize: 14 }}>{c.cluster_label} · {c.modality_origin}</strong>
                    <span className={`pill mono ${c.classification === "BIOLOGICAL_CANDIDATE" ? "unfamiliar" : "noise"}`} style={{ fontSize: 10 }}>
                      {c.classification}
                    </span>
                  </div>
                  <p style={{ margin: "6px 0 8px", color: "var(--text-muted)", lineHeight: 1.45 }}>{c.summary_text}</p>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                    <span className="pill mono" style={{ fontSize: 10 }}>Members: {c.member_count}</span>
                    <span className="pill mono" style={{ fontSize: 10 }}>Sites: {c.site_spread}</span>
                    <span className="pill mono" style={{ fontSize: 10 }}>Priority: {c.mean_priority_score.toFixed(1)}</span>
                    {c.mean_ndsi != null && <span className="pill mono" style={{ fontSize: 10 }}>NDSI: {c.mean_ndsi.toFixed(2)}</span>}
                    {c.sample_obs_ids[0] && (
                      <button
                        type="button"
                        className="btn"
                        style={{ padding: "3px 9px", fontSize: 11, marginLeft: "auto" }}
                        onClick={(e) => { e.stopPropagation(); onOpenObs(c.sample_obs_ids[0]); }}
                      >
                        Inspect Sample →
                      </button>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
