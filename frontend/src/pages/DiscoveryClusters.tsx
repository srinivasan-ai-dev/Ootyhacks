import React, { useEffect, useRef, useState } from "react";
import { CheckCircle2, Link2, RefreshCw, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { canopyApi } from "../api/client";
import type { DiscoveryClustersResponse } from "../types/canopy";

interface Props {
  onOpenObs: (obsId: string) => void;
}

type Pt = DiscoveryClustersResponse["points"][number];
type ModFilter = "ALL" | "AUDIO" | "VISION";

const isVisionPt = (p: Pt) => p.modality_mode === "IMAGE_ONLY";
const isAudioPt = (p: Pt) => p.modality_mode !== "IMAGE_ONLY";

const CLUSTER_COLORS = ["#06b6d4", "#a78bfa", "#10b981", "#f59e0b", "#38bdf8", "#f472b6"];

export function DiscoveryClusters({ onOpenObs }: Props) {
  const [data, setData] = useState<DiscoveryClustersResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const [modFilter, setModFilter] = useState<ModFilter>("ALL");
  const [runSsl, setRunSsl] = useState(false);
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [hoveredPt, setHoveredPt] = useState<{ pt: Pt; x: number; y: number } | null>(null);
  const [selectedClusterId, setSelectedClusterId] = useState<string | null>(null);
  const [canvasTick, setCanvasTick] = useState(0);

  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const dragRef = useRef<{ active: boolean; sx: number; sy: number; ox: number; oy: number }>({
    active: false, sx: 0, sy: 0, ox: 0, oy: 0,
  });
  const movedRef = useRef(false);
  const screenPtsRef = useRef<Array<{ pt: Pt; sx: number; sy: number }>>([]);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const load = () => {
    setLoading(true);
    setLoadErr(null);
    canopyApi
      .getClusters()
      .then((res) => {
        setData(res);
      })
      .catch((e) => {
        setLoadErr(e instanceof Error ? e.message : String(e));
      })
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
  }, []);

  // Global mouseup guard so dragging outside canvas releases cleanly
  useEffect(() => {
    const onUp = () => {
      dragRef.current.active = false;
    };
    window.addEventListener("mouseup", onUp);
    return () => window.removeEventListener("mouseup", onUp);
  }, []);

  // Non-passive wheel listener for smooth zoom without scrolling the page
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.15 : 0.87;
      setZoom((z) => Math.max(0.6, Math.min(4.0, z * factor)));
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [data]);

  // ResizeObserver redraw on container resize
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => setCanvasTick((t) => t + 1));
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [data]);

  const handleRecluster = async () => {
    setBusy(true);
    setStatusMsg(null);
    try {
      const res = await canopyApi.recluster(runSsl, 2);
      const cluCnt = String(res.clusters_created ?? "?");
      const proj = String(res.projection_method ?? "UMAP");
      const sil = res.silhouette_post_ssl != null ? Number(res.silhouette_post_ssl).toFixed(3) : "—";
      const sslNote = runSsl ? (res.ssl_adapted ? " · SSL Adapted ✓" : " · SSL Reverted (guard)") : "";
      setStatusMsg(`Re-clustered: ${cluCnt} clusters (${proj}, Silhouette=${sil}${sslNote})`);
      load();
    } catch (e) {
      setStatusMsg(`Error: ${String(e)}`);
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

    ctx.fillStyle = "#060c0f";
    ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = "rgba(30, 50, 60, 0.42)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 8; i++) {
      ctx.beginPath(); ctx.moveTo((W * i) / 8, 0); ctx.lineTo((W * i) / 8, H); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, (H * i) / 8); ctx.lineTo(W, (H * i) / 8); ctx.stroke();
    }

    const activePts =
      modFilter === "AUDIO"
        ? data.points.filter(isAudioPt)
        : modFilter === "VISION"
          ? data.points.filter(isVisionPt)
          : data.points;

    if (activePts.length === 0) {
      ctx.fillStyle = "#8aa3b0";
      ctx.font = "13px sans-serif";
      ctx.fillText("No points in this view. Click Re-Cluster or switch modality filter.", 28, H / 2);
      screenPtsRef.current = [];
      return;
    }

    const applyZoomPan = (bx: number, by: number): [number, number] => [
      (bx - W / 2) * zoom + W / 2 + pan.x,
      (by - H / 2) * zoom + H / 2 + pan.y,
    ];

    // Map each point into either full-canvas (single modality) OR clean Dual-Manifold split (ALL)
    const mapBounds = (subset: Pt[], x0: number, x1: number, y0: number, y1: number) => {
      const xs = subset.map((p) => p.umap_x);
      const ys = subset.map((p) => p.umap_y);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);
      const dx = Math.max(0.2, maxX - minX);
      const dy = Math.max(0.2, maxY - minY);
      const map = new Map<string, [number, number]>();
      for (const p of subset) {
        const bx = x0 + ((p.umap_x - minX) / dx) * (x1 - x0);
        const by = y1 - ((p.umap_y - minY) / dy) * (y1 - y0);
        map.set(p.obs_id, applyZoomPan(bx, by));
      }
      return map;
    };

    const posMap = new Map<string, [number, number]>();
    if (modFilter === "ALL") {
      const audPts = data.points.filter(isAudioPt);
      const visPts = data.points.filter(isVisionPt);
      const midX = W / 2;

      // Subtle vertical divider & panel titles
      ctx.save();
      ctx.strokeStyle = "rgba(43, 69, 82, 0.8)";
      ctx.setLineDash([5, 5]);
      ctx.beginPath(); ctx.moveTo(midX, 28); ctx.lineTo(midX, H - 16); ctx.stroke();
      ctx.restore();

      ctx.fillStyle = "#67e8f9";
      ctx.font = "bold 10.5px ui-monospace, monospace";
      ctx.fillText(`AUDIO MANIFOLD · YAMNet/BirdNET 1024-d (${audPts.length})`, 18, 22);
      ctx.fillStyle = "#c4b5fd";
      ctx.fillText(`VISION MANIFOLD · BioCLIP 512-d (${visPts.length})`, midX + 18, 22);

      if (audPts.length) {
        for (const [k, v] of mapBounds(audPts, 48, midX - 48, 86, H - 68)) posMap.set(k, v);
      }
      if (visPts.length) {
        for (const [k, v] of mapBounds(visPts, midX + 48, W - 48, 86, H - 68)) posMap.set(k, v);
      }
    } else {
      for (const [k, v] of mapBounds(activePts, 68, W - 68, 78, H - 62)) posMap.set(k, v);
    }

    const colorByCluster = new Map<string, string>();
    data.clusters.forEach((c, idx) => {
      colorByCluster.set(c.cluster_id, c.classification === "ENV_ARTEFACT" ? "#64748b" : CLUSTER_COLORS[idx % CLUSTER_COLORS.length]);
    });

    // Cluster halo rings — in Dual Split (ALL) mode draw separate halo per populated side
    // so NO halo ever slices across the center divider.
    const drawHaloGroup = (
      members: Pt[],
      col: string,
      isSel: boolean,
      label: string,
      idx: number,
      xClipMin?: number,
      xClipMax?: number
    ) => {
      const mCoords = members.map((m) => posMap.get(m.obs_id)!).filter(Boolean);
      if (mCoords.length === 0) return;
      const cx = mCoords.reduce((a, b) => a + b[0], 0) / mCoords.length;
      const cy = mCoords.reduce((a, b) => a + b[1], 0) / mCoords.length;
      let maxR = Math.max(24, ...mCoords.map((p) => Math.hypot(p[0] - cx, p[1] - cy))) + 16;
      if (xClipMin !== undefined && xClipMax !== undefined) {
        const halfAvail = Math.max(18, Math.min(cx - xClipMin, xClipMax - cx) - 6);
        maxR = Math.min(maxR, halfAvail);
      }

      ctx.save();
      if (xClipMin !== undefined && xClipMax !== undefined) {
        ctx.beginPath();
        ctx.rect(xClipMin, 0, Math.max(0, xClipMax - xClipMin), H);
        ctx.clip();
      }
      ctx.beginPath();
      ctx.arc(cx, cy, maxR, 0, Math.PI * 2);
      ctx.fillStyle = `${col}1c`;
      ctx.fill();
      ctx.strokeStyle = isSel ? "#10b981" : `${col}88`;
      ctx.lineWidth = isSel ? 2.4 : 1.2;
      ctx.setLineDash([4, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      const labelY = idx % 2 === 0 ? cy - maxR - 9 : cy + maxR + 15;
      ctx.fillStyle = isSel ? "#10b981" : col;
      ctx.font = "bold 11px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText(label, cx, Math.max(40, Math.min(H - 10, labelY)));
      ctx.textAlign = "left";
      ctx.restore();
    };

    data.clusters.forEach((clu, idx) => {
      const members = activePts.filter((p) => p.cluster_id === clu.cluster_id);
      if (members.length === 0) return;
      const col = colorByCluster.get(clu.cluster_id) || "#06b6d4";
      const isSel = selectedClusterId === clu.cluster_id;

      if (modFilter === "ALL") {
        const midX = W / 2;
        const leftMembers = members.filter(isAudioPt);
        const rightMembers = members.filter(isVisionPt);
        const isSplit = leftMembers.length > 0 && rightMembers.length > 0;
        if (leftMembers.length > 0) {
          drawHaloGroup(
            leftMembers,
            col,
            isSel,
            isSplit ? `${clu.cluster_label} (${leftMembers.length}/${members.length})` : `${clu.cluster_label} · ${clu.member_count} obs`,
            idx,
            0,
            midX - 2
          );
        }
        if (rightMembers.length > 0) {
          drawHaloGroup(
            rightMembers,
            col,
            isSel,
            isSplit ? `${clu.cluster_label} (${rightMembers.length}/${members.length})` : `${clu.cluster_label} · ${clu.member_count} obs`,
            idx + (isSplit ? 1 : 0),
            midX + 2,
            W
          );
        }
      } else {
        drawHaloGroup(members, col, isSel, `${clu.cluster_label} · ${clu.member_count} obs`, idx);
      }
    });

    // Draw dots
    const hitList: Array<{ pt: Pt; sx: number; sy: number }> = [];
    for (const pt of activePts) {
      const coords = posMap.get(pt.obs_id);
      if (!coords) continue;
      const [px, py] = coords;
      hitList.push({ pt, sx: px, sy: py });
      const col = pt.cluster_id ? (colorByCluster.get(pt.cluster_id) || "#06b6d4") : "#f59e0b";
      const isHov = hoveredPt?.pt.obs_id === pt.obs_id;
      const faded = selectedClusterId !== null && pt.cluster_id !== selectedClusterId;

      ctx.globalAlpha = faded ? 0.22 : 1;
      if (isHov) {
        ctx.beginPath();
        ctx.arc(px, py, 14, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(16, 185, 129, 0.22)";
        ctx.fill();
      }
      ctx.beginPath();
      ctx.arc(px, py, isHov ? 8 : 6, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();
      ctx.lineWidth = isHov ? 2.2 : 1.2;
      ctx.strokeStyle = "#060c0f";
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
    screenPtsRef.current = hitList;
  }, [data, modFilter, hoveredPt, selectedClusterId, zoom, pan, canvasTick]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (dragRef.current.active) {
      const dx = mx - dragRef.current.sx;
      const dy = my - dragRef.current.sy;
      if (Math.hypot(dx, dy) > 4) {
        movedRef.current = true;
      }
      setPan({ x: dragRef.current.ox + dx, y: dragRef.current.oy + dy });
      return;
    }
    let best: { pt: Pt; x: number; y: number; d: number } | null = null;
    for (const item of screenPtsRef.current) {
      const d = Math.hypot(item.sx - mx, item.sy - my);
      if (d <= 15 && (!best || d < best.d)) best = { pt: item.pt, x: item.sx, y: item.sy, d };
    }
    setHoveredPt(best ? { pt: best.pt, x: best.x, y: best.y } : null);
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    movedRef.current = false;
    dragRef.current = { active: true, sx: e.clientX - rect.left, sy: e.clientY - rect.top, ox: pan.x, oy: pan.y };
  };

  const canvasW = canvasRef.current?.clientWidth || 720;
  const canvasH = canvasRef.current?.clientHeight || 460;
  const tooltipLeft = hoveredPt
    ? hoveredPt.x + 280 > canvasW
      ? Math.max(8, hoveredPt.x - 270)
      : hoveredPt.x + 14
    : 0;
  const tooltipTop = hoveredPt
    ? hoveredPt.y - 78 < 8
      ? Math.min(canvasH - 86, hoveredPt.y + 14)
      : Math.max(8, hoveredPt.y - 78)
    : 0;

  if (loading && !data) {
    return <div className="panel" style={{ padding: 28, textAlign: "center" }}>Loading discovery clusters...</div>;
  }

  if (loadErr && !data) {
    return (
      <div className="panel" style={{ padding: 28, textAlign: "center", display: "flex", flexDirection: "column", gap: 10, alignItems: "center" }}>
        <div className="pill threat" style={{ whiteSpace: "normal" }}>Failed to load clusters: {loadErr}</div>
        <button type="button" className="btn btn-primary" onClick={load}>Retry</button>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="panel" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
        <div>
          <h2 className="font-display" style={{ margin: 0, fontSize: 18 }}>Uncharted Islands — Unknown Biological Clusters</h2>
          <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
            Dual-Manifold View (orthogonal Audio 1024-d &amp; Vision 512-d subspaces auto-expanded) · Scroll zoom, drag pan, click any dot
          </div>
        </div>
        <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, margin: 0, cursor: "pointer" }}>
            <input type="checkbox" checked={runSsl} onChange={(e) => setRunSsl(e.target.checked)} style={{ width: "auto" }} />
            Fit CPU InfoNCE SSL Adapter
          </label>
          <button type="button" className="btn btn-primary" disabled={busy} onClick={handleRecluster}>
            <RefreshCw size={13} /> {busy ? "Clustering..." : "Re-Cluster"}
          </button>
        </div>
      </div>

      {statusMsg && (
        <div className={`pill mono ${statusMsg.startsWith("Error") ? "threat" : "known"}`} style={{ padding: "7px 12px", borderRadius: 8 }}>
          <CheckCircle2 size={13} /> {statusMsg}
        </div>
      )}

      <div className="triage-split">
        <div className="panel">
          <h3 className="panel-title">
            <div style={{ display: "inline-flex", border: "1px solid var(--border-strong)", borderRadius: 7, overflow: "hidden" }}>
              {(["ALL", "AUDIO", "VISION"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => { setModFilter(m); setZoom(1); setPan({ x: 0, y: 0 }); }}
                  style={{
                    border: 0,
                    padding: "4px 10px",
                    fontSize: 10.5,
                    cursor: "pointer",
                    background: modFilter === m ? "var(--emerald-dim)" : "var(--bg-root)",
                    color: modFilter === m ? "var(--emerald)" : "var(--text-muted)",
                    fontWeight: modFilter === m ? 700 : 500,
                  }}
                >
                  {m === "ALL" ? "Dual Split (All)" : m === "AUDIO" ? "Audio Only" : "Vision Only"}
                </button>
              ))}
            </div>
            <div style={{ display: "flex", gap: 5, alignItems: "center" }}>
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
              onClick={() => { if (!movedRef.current && hoveredPt) onOpenObs(hoveredPt.pt.obs_id); }}
              style={{ width: "100%", height: 460, display: "block", borderRadius: 10, border: "1px solid var(--border-strong)", cursor: hoveredPt ? "pointer" : "grab" }}
            />
            {hoveredPt && (
              <div
                style={{
                  position: "absolute",
                  left: tooltipLeft,
                  top: tooltipTop,
                  maxWidth: 260,
                  background: "rgba(6, 11, 14, 0.95)",
                  border: "1px solid var(--emerald)",
                  borderRadius: 8,
                  padding: "7px 10px",
                  fontSize: 11,
                  pointerEvents: "none",
                  boxShadow: "0 8px 24px rgba(0,0,0,0.45)",
                }}
              >
                <div className="mono" style={{ fontWeight: 700, color: "var(--emerald)" }}>{hoveredPt.pt.obs_id}</div>
                <div style={{ color: "var(--text-muted)" }}>{hoveredPt.pt.cluster_label || "Unclustered"} · {hoveredPt.pt.site_id} · {hoveredPt.pt.modality_mode}</div>
                <div className="mono">Priority: {hoveredPt.pt.priority_score.toFixed(1)} · Click to inspect →</div>
              </div>
            )}
          </div>

          <div style={{ display: "flex", gap: 12, marginTop: 10, fontSize: 11, color: "var(--text-muted)", flexWrap: "wrap" }} className="mono">
            {data?.clusters.map((c, idx) => {
              const col = c.classification === "ENV_ARTEFACT" ? "#64748b" : CLUSTER_COLORS[idx % CLUSTER_COLORS.length];
              return (
                <span key={c.cluster_id} style={{ display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer" }} onClick={() => setSelectedClusterId(selectedClusterId === c.cluster_id ? null : c.cluster_id)}>
                  <span style={{ width: 9, height: 9, borderRadius: "50%", background: col, display: "inline-block" }} />
                  {c.cluster_label} ({c.modality_origin}){c.classification === "ENV_ARTEFACT" ? " · Artefact" : ""}
                </span>
              );
            })}
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span style={{ width: 9, height: 9, borderRadius: "50%", background: "#f59e0b", display: "inline-block" }} />
              Unclustered Outlier
            </span>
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
              <Link2 size={14} /> Cross-Modal Link: {lnk.audio_cluster_id} ↔ {lnk.vision_cluster_id} ({lnk.co_occurrence_count} co-occurrences)
            </div>
          ))}
          {data?.clusters.map((c, idx) => {
            const isSel = selectedClusterId === c.cluster_id;
            const col = c.classification === "ENV_ARTEFACT" ? "#64748b" : CLUSTER_COLORS[idx % CLUSTER_COLORS.length];
            return (
              <div
                key={c.cluster_id}
                className="card"
                style={{
                  fontSize: 12,
                  cursor: "pointer",
                  borderLeft: `3px solid ${col}`,
                  borderColor: isSel ? "var(--emerald)" : undefined,
                  background: isSel ? "rgba(16,185,129,0.06)" : undefined,
                }}
                onClick={() => setSelectedClusterId(isSel ? null : c.cluster_id)}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <strong className="font-display" style={{ fontSize: 14, color: col }}>{c.cluster_label} · {c.modality_origin}</strong>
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
          })}
        </div>
      </div>
    </div>
  );
}
