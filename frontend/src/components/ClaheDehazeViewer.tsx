import React, { useEffect, useRef, useState } from "react";
import type { SubEvent } from "../types/canopy";

interface Props {
  imageUrl?: string | null;
  dehazedUrl?: string | null;
  visionDiag: Record<string, unknown>;
  roiEvents: SubEvent[];
}

export function ClaheDehazeViewer({ imageUrl, dehazedUrl, visionDiag, roiEvents }: Props) {
  const [sliderPct, setSliderPct] = useState(50);
  const [dragging, setDragging] = useState(false);
  const [imgErr, setImgErr] = useState(false);
  const [dehazedErr, setDehazedErr] = useState(false);
  const [natAspect, setNatAspect] = useState<number | null>(null);
  const frameRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setImgErr(false);
    setNatAspect(null);
  }, [imageUrl]);

  useEffect(() => {
    setDehazedErr(false);
  }, [dehazedUrl]);

  if (!imageUrl) {
    return (
      <div className="card" style={{ color: "var(--text-muted)", fontSize: 12 }}>
        No camera-trap image attached (running in Acoustic / Tabular mode).
      </div>
    );
  }

  const sharp = Number(visionDiag.sharpness_score ?? 0);
  const haze = Number(visionDiag.haze_fog_index ?? 0);
  const exp = Number(visionDiag.exposure_score ?? 0);
  const hasDehazed = Boolean(dehazedUrl && !dehazedErr);

  const updateFromClientX = (clientX: number) => {
    const rect = frameRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSliderPct(Math.max(4, Math.min(96, pct)));
  };

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!hasDehazed) return;
    setDragging(true);
    e.currentTarget.setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  };

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging || !hasDehazed) return;
    updateFromClientX(e.clientX);
  };

  const onHandleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSliderPct((p) => Math.max(4, p - (e.shiftKey ? 10 : 3)));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setSliderPct((p) => Math.min(96, p + (e.shiftKey ? 10 : 3)));
    } else if (e.key === "Home") {
      e.preventDefault();
      setSliderPct(4);
    } else if (e.key === "End") {
      e.preventDefault();
      setSliderPct(96);
    }
  };

  return (
    <div className="card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6 }}>
        <span style={{ fontSize: 12.5, fontWeight: 600 }}>Camera-Trap ROI &amp; CLAHE Dehaze Inspection</span>
        <div style={{ display: "flex", gap: 6 }}>
          <span className="pill mono">Sharp {(sharp * 100).toFixed(0)}%</span>
          <span className={`pill mono ${haze > 0.55 ? "ambiguous" : ""}`}>Haze {(haze * 100).toFixed(0)}%</span>
          <span className="pill mono">Exp {(exp * 100).toFixed(0)}%</span>
        </div>
      </div>

      {imgErr ? (
        <div
          style={{
            padding: "28px 16px",
            textAlign: "center",
            borderRadius: 10,
            border: "1px dashed var(--border-strong)",
            background: "#04080a",
            color: "var(--text-muted)",
            fontSize: 12,
          }}
        >
          Camera-trap image could not be loaded ({imageUrl}).
        </div>
      ) : (
        <div style={{ display: "flex", justifyContent: "center", background: "#04080a", borderRadius: 10, border: "1px solid var(--border-strong)", overflow: "hidden" }}>
          <div
            ref={frameRef}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={() => setDragging(false)}
            onPointerCancel={() => setDragging(false)}
            style={{
              position: "relative",
              display: "inline-block",
              maxWidth: "100%",
              width: natAspect ? "fit-content" : "100%",
              aspectRatio: natAspect ? `${natAspect}` : "16 / 10",
              maxHeight: 460,
              cursor: hasDehazed ? (dragging ? "grabbing" : "ew-resize") : "default",
              userSelect: "none",
              touchAction: "none",
            }}
          >
            <img
              src={imageUrl}
              alt="Raw camera trap"
              draggable={false}
              onLoad={(e) => {
                const img = e.currentTarget;
                if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                  setNatAspect(img.naturalWidth / img.naturalHeight);
                }
              }}
              onError={() => setImgErr(true)}
              style={{
                display: "block",
                maxWidth: "100%",
                maxHeight: 460,
                width: "100%",
                height: "100%",
                objectFit: "contain",
              }}
            />

            {hasDehazed && dehazedUrl && (
              <img
                src={dehazedUrl}
                alt="CLAHE Dehazed"
                draggable={false}
                onError={() => setDehazedErr(true)}
                style={{
                  position: "absolute",
                  inset: 0,
                  width: "100%",
                  height: "100%",
                  objectFit: "contain",
                  clipPath: `inset(0 ${100 - sliderPct}% 0 0)`,
                  pointerEvents: "none",
                }}
              />
            )}

            {/* Bounding boxes & confidence badges mapped 1:1 to natural image bounds */}
            <svg
              viewBox="0 0 100 100"
              preserveAspectRatio="none"
              style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}
            >
              {roiEvents.map((ev) => {
                if (!ev.bbox_norm) return null;
                const [x1, y1, x2, y2] = ev.bbox_norm;
                const color = ev.gate_status === "KNOWN_SPECIES" ? "#10b981" : "#06b6d4";
                return (
                  <g key={ev.sub_event_id}>
                    <rect
                      x={x1 * 100}
                      y={y1 * 100}
                      width={Math.max(1, (x2 - x1) * 100)}
                      height={Math.max(1, (y2 - y1) * 100)}
                      fill="rgba(16, 185, 129, 0.08)"
                      stroke={color}
                      strokeWidth={0.7}
                    />
                  </g>
                );
              })}
            </svg>

            {roiEvents.map((ev) => {
              if (!ev.bbox_norm) return null;
              const [x1, y1] = ev.bbox_norm;
              const color = ev.gate_status === "KNOWN_SPECIES" ? "var(--emerald)" : "var(--cyan)";
              const confPct = Math.round(Number(ev.roi_confidence ?? ev.confidence ?? 0) * 100);
              return (
                <span
                  key={`lbl-${ev.sub_event_id}`}
                  className="mono"
                  style={{
                    position: "absolute",
                    left: `${Math.min(82, Math.max(1, x1 * 100))}%`,
                    top: `${Math.max(2, y1 * 100 - 7)}%`,
                    fontSize: 9.5,
                    padding: "1px 5px",
                    borderRadius: 4,
                    background: "rgba(6, 11, 14, 0.85)",
                    border: `1px solid ${color}`,
                    color,
                    pointerEvents: "none",
                  }}
                >
                  {confPct}% ROI
                </span>
              );
            })}

            {/* Vertical Split Divider + Accessible Drag Handle */}
            {hasDehazed && (
              <div
                style={{
                  position: "absolute",
                  top: 0,
                  bottom: 0,
                  left: `${sliderPct}%`,
                  width: 2,
                  background: "var(--emerald)",
                  transform: "translateX(-50%)",
                  boxShadow: "0 0 12px rgba(16, 185, 129, 0.7)",
                  pointerEvents: "none",
                }}
              >
                <div
                  role="slider"
                  tabIndex={0}
                  aria-label="CLAHE dehaze comparison split position"
                  aria-valuemin={4}
                  aria-valuemax={96}
                  aria-valuenow={Math.round(sliderPct)}
                  onKeyDown={onHandleKeyDown}
                  style={{
                    position: "absolute",
                    top: "50%",
                    left: "50%",
                    transform: "translate(-50%, -50%)",
                    width: 30,
                    height: 30,
                    borderRadius: "50%",
                    background: "rgba(6, 11, 14, 0.88)",
                    border: "2px solid var(--emerald)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    color: "var(--emerald)",
                    fontSize: 12,
                    fontWeight: 700,
                    pointerEvents: "auto",
                    cursor: "ew-resize",
                  }}
                >
                  ⇆
                </div>
              </div>
            )}

            {/* Translucent Corner Badges */}
            {hasDehazed && sliderPct >= 14 && (
              <span
                className="mono"
                style={{
                  position: "absolute",
                  top: 8,
                  left: 8,
                  fontSize: 10,
                  padding: "2px 7px",
                  borderRadius: 5,
                  background: "rgba(6, 11, 14, 0.78)",
                  backdropFilter: "blur(6px)",
                  border: "1px solid rgba(16, 185, 129, 0.45)",
                  color: "var(--emerald)",
                  pointerEvents: "none",
                }}
              >
                CLAHE DEHAZED
              </span>
            )}
            <span
              className="mono"
              style={{
                position: "absolute",
                top: 8,
                right: 8,
                fontSize: 10,
                padding: "2px 7px",
                borderRadius: 5,
                background: "rgba(6, 11, 14, 0.78)",
                backdropFilter: "blur(6px)",
                border: "1px solid var(--border-strong)",
                color: "var(--text-muted)",
                pointerEvents: "none",
              }}
            >
              RAW ORIGINAL
            </span>
          </div>
        </div>
      )}

      {hasDehazed && !imgErr && (
        <div style={{ fontSize: 11, color: "var(--text-subtle)", display: "flex", justifyContent: "space-between" }}>
          <span>Drag across image (or use ←/→) — L-channel CLAHE removes haze/fog contrast{sharp < 0.25 ? " (optical blur remains)" : ""}</span>
          <span className="mono">{Math.round(sliderPct)}%</span>
        </div>
      )}
    </div>
  );
}
