import { useState } from "react";
import type { SubEvent } from "../types/canopy";

interface Props {
  imageUrl?: string | null;
  dehazedUrl?: string | null;
  visionDiag: Record<string, unknown>;
  roiEvents: SubEvent[];
}

export function ClaheDehazeViewer({ imageUrl, dehazedUrl, visionDiag, roiEvents }: Props) {
  const [sliderPct, setSliderPct] = useState(50);

  if (!imageUrl) {
    return (
      <div className="card" style={{ color: "var(--text-muted)", fontSize: 12 }}>
        No camera-trap image attached (running in Acoustic/Tabular mode).
      </div>
    );
  }

  const sharp = Number(visionDiag.sharpness_score ?? 0);
  const haze = Number(visionDiag.haze_fog_index ?? 0);
  const exp = Number(visionDiag.exposure_score ?? 0);

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8, flexWrap: "wrap", gap: 6 }}>
        <span style={{ fontSize: 12, fontWeight: 600 }}>Camera-Trap ROI & CLAHE Dehaze Inspection</span>
        <div style={{ display: "flex", gap: 6 }}>
          <span className="pill mono">Sharp {(sharp * 100).toFixed(0)}%</span>
          <span className={`pill mono ${haze > 0.55 ? "ambiguous" : ""}`}>Haze {(haze * 100).toFixed(0)}%</span>
          <span className="pill mono">Exp {(exp * 100).toFixed(0)}%</span>
        </div>
      </div>

      <div style={{ position: "relative", width: "100%", borderRadius: 8, overflow: "hidden", background: "#05090b" }}>
        <img src={imageUrl} alt="Raw camera trap" style={{ display: "block", width: "100%", height: "auto" }} />
        {dehazedUrl && (
          <img
            src={dehazedUrl}
            alt="CLAHE Dehazed"
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              objectFit: "cover",
              clipPath: `inset(0 ${100 - sliderPct}% 0 0)`,
              pointerEvents: "none",
            }}
          />
        )}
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
                  width={(x2 - x1) * 100}
                  height={(y2 - y1) * 100}
                  fill="none"
                  stroke={color}
                  strokeWidth={0.7}
                />
              </g>
            );
          })}
          {dehazedUrl && (
            <line x1={sliderPct} y1={0} x2={sliderPct} y2={100} stroke="#f59e0b" strokeWidth={0.6} />
          )}
        </svg>
      </div>

      {dehazedUrl && (
        <div style={{ marginTop: 8, display: "flex", alignItems: "center", gap: 10, fontSize: 11, color: "var(--text-muted)" }}>
          <span>CLAHE Dehazed</span>
          <input
            type="range"
            min={0}
            max={100}
            value={sliderPct}
            onChange={(e) => setSliderPct(Number(e.target.value))}
            style={{ flex: 1 }}
          />
          <span>Raw Original</span>
        </div>
      )}
    </div>
  );
}

