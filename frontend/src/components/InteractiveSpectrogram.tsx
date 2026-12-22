import { useEffect, useRef, useState } from "react";
import type { SubEvent } from "../types/canopy";

interface Props {
  audioUrl?: string | null;
  spectrogramUrl?: string | null;
  pcenUrl?: string | null;
  audioDiag: Record<string, unknown>;
  audioEvents: SubEvent[];
}

export function InteractiveSpectrogram({
  audioUrl,
  spectrogramUrl,
  pcenUrl,
  audioDiag,
  audioEvents,
}: Props) {
  const [mode, setMode] = useState<"LOGMEL" | "PCEN">("LOGMEL");
  const [currentTime, setCurrentTime] = useState(0);
  const [imgErr, setImgErr] = useState(false);
  const [audioErr, setAudioErr] = useState(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const activeImg = mode === "PCEN" && pcenUrl ? pcenUrl : spectrogramUrl;

  useEffect(() => {
    setImgErr(false);
  }, [activeImg]);

  useEffect(() => {
    setAudioErr(false);
    setCurrentTime(0);
  }, [audioUrl]);

  if (!audioDiag.present) {
    return (
      <div className="card" style={{ color: "var(--text-muted)", fontSize: 12 }}>
        No acoustic stream attached (running in Vision/Tabular mode).
      </div>
    );
  }

  const meta = (audioDiag.spectrogram_meta || {}) as Record<string, number>;
  const dur = Math.max(0.1, Number(meta.duration_s || audioDiag.duration_s || 4.0));
  const fMin = Number(meta.f_min_hz || 80);
  const fMax = Math.max(fMin + 100, Number(meta.f_max_hz || 12000));
  const wPx = Number(meta.width_px || 960);
  const hPx = Number(meta.height_px || 360);
  const pLeft = Number(meta.plot_left_px || 77);
  const pRight = Number(meta.plot_right_px || 931);
  const pTop = Number(meta.plot_top_px || 36);
  const pBot = Number(meta.plot_bottom_px || 310);

  const mapTimeX = (t: number) => pLeft + (Math.min(Math.max(t, 0), dur) / dur) * (pRight - pLeft);
  const mapFreqY = (f: number) => pBot - (Math.min(Math.max(f, fMin), fMax) - fMin) / (fMax - fMin) * (pBot - pTop);

  const jumpTo = (t: number) => {
    if (audioRef.current) {
      audioRef.current.currentTime = t;
      audioRef.current.play().catch(() => {});
    }
  };

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8, flexWrap: "wrap", gap: 6 }}>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <span style={{ fontSize: 12, fontWeight: 600 }}>Bioacoustic Spectrogram</span>
          {pcenUrl && (
            <div style={{ display: "inline-flex", border: "1px solid var(--border)", borderRadius: 6, overflow: "hidden" }}>
              <button
                type="button"
                onClick={() => setMode("LOGMEL")}
                style={{
                  border: 0,
                  padding: "2px 8px",
                  fontSize: 11,
                  cursor: "pointer",
                  background: mode === "LOGMEL" ? "var(--emerald-dim)" : "transparent",
                  color: mode === "LOGMEL" ? "var(--emerald)" : "var(--text-muted)",
                }}
              >
                Log-Mel
              </button>
              <button
                type="button"
                onClick={() => setMode("PCEN")}
                style={{
                  border: 0,
                  padding: "2px 8px",
                  fontSize: 11,
                  cursor: "pointer",
                  background: mode === "PCEN" ? "var(--cyan-dim)" : "transparent",
                  color: mode === "PCEN" ? "var(--cyan)" : "var(--text-muted)",
                }}
              >
                PCEN Denoised
              </button>
            </div>
          )}
        </div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <span className="pill mono">SNR {Number(audioDiag.snr_active_db ?? 0).toFixed(1)} dB</span>
          <span className="pill mono">NDSI {Number(audioDiag.ndsi ?? 0).toFixed(2)}</span>
          <span className="pill mono">ACI {Number(audioDiag.aci_norm ?? 0).toFixed(2)}</span>
          {Boolean(audioDiag.overlap_detected) && (
            <span className="pill ambiguous">Overlap ({audioEvents.length} events)</span>
          )}
        </div>
      </div>

      {activeImg && (
        imgErr ? (
          <div
            style={{
              padding: "24px 14px",
              textAlign: "center",
              borderRadius: 8,
              border: "1px dashed var(--border-strong)",
              background: "#04080a",
              color: "var(--text-muted)",
              fontSize: 12,
            }}
          >
            Spectrogram image unavailable ({activeImg}).
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <div style={{ position: "relative", width: "100%", borderRadius: 8, overflow: "hidden" }}>
              <img
                src={activeImg}
                alt="Audio spectrogram (Mel-scaled frequency axis)"
                onError={() => setImgErr(true)}
                style={{ display: "block", width: "100%", height: "auto" }}
              />
              <svg
                viewBox={`0 0 ${wPx} ${hPx}`}
                style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }}
              >
                {audioEvents.map((ev) => {
                  const x1 = mapTimeX(ev.t_start_s ?? 0);
                  const x2 = mapTimeX(ev.t_end_s ?? dur);
                  const yTop = mapFreqY(ev.f_max_hz ?? fMax);
                  const yBot = mapFreqY(ev.f_min_hz ?? fMin);
                  const snrText = `${Number(ev.band_snr_db ?? 0).toFixed(0)}dB`;
                  const labelText = `${ev.band_label || "EVENT"} (${snrText})`;
                  const pillW = Math.max(54, labelText.length * 6.4 + 10);
                  const lblX = Math.min(pRight - pillW - 2, x1 + 3);
                  const lblY = Math.max(pTop + 2, Math.min(pBot - 18, yTop + 3));
                  return (
                    <g key={ev.sub_event_id} style={{ cursor: "pointer" }} onClick={() => jumpTo(ev.t_start_s ?? 0)}>
                      <title>{`${labelText} · ${(ev.t_start_s ?? 0).toFixed(2)}s–${(ev.t_end_s ?? dur).toFixed(2)}s · ${Math.round(ev.f_min_hz ?? fMin)}–${Math.round(ev.f_max_hz ?? fMax)} Hz (click to play)`}</title>
                      <rect
                        x={x1}
                        y={yTop}
                        width={Math.max(4, x2 - x1)}
                        height={Math.max(4, yBot - yTop)}
                        fill="rgba(16, 185, 129, 0.10)"
                        stroke="#10b981"
                        strokeWidth={2}
                      />
                      <rect
                        x={lblX}
                        y={lblY}
                        width={pillW}
                        height={16}
                        rx={4}
                        fill="rgba(6, 11, 14, 0.84)"
                        stroke="rgba(16, 185, 129, 0.45)"
                        strokeWidth={0.8}
                      />
                      <text x={lblX + 5} y={lblY + 11.5} fill="#e6f1f5" fontSize="10.5" fontWeight="bold" fontFamily="ui-monospace, monospace">
                        {labelText}
                      </text>
                    </g>
                  );
                })}
                {currentTime > 0 && (
                  <line x1={mapTimeX(currentTime)} y1={pTop} x2={mapTimeX(currentTime)} y2={pBot} stroke="#f59e0b" strokeWidth={2} />
                )}
              </svg>
            </div>
            <div className="mono" style={{ fontSize: 10, color: "var(--text-subtle)", display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 4 }}>
              <span>Y-axis: Mel-spaced frequency scale (mapped onto linear {Math.round(fMin)}–{Math.round(fMax)} Hz extent)</span>
              <span>Click any green box to jump playback</span>
            </div>
          </div>
        )
      )}

      {audioUrl && (
        audioErr ? (
          <div style={{ marginTop: 8, fontSize: 11.5, color: "var(--amber)" }}>
            Audio playback unavailable for this stream ({audioUrl}).
          </div>
        ) : (
          <audio
            ref={audioRef}
            controls
            src={audioUrl}
            onError={() => setAudioErr(true)}
            onTimeUpdate={(e) => setCurrentTime((e.target as HTMLAudioElement).currentTime)}
            style={{ width: "100%", marginTop: 8, height: 34 }}
          />
        )
      )}
    </div>
  );
}

