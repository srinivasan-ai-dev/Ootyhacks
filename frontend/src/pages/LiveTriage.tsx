import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronUp, FileAudio, Play, ShieldAlert, Sparkles, Upload } from "lucide-react";
import { canopyApi } from "../api/client";
import { ClaheDehazeViewer } from "../components/ClaheDehazeViewer";
import { GateBadge } from "../components/GateBadge";
import { InteractiveSpectrogram } from "../components/InteractiveSpectrogram";
import { MarkdownDossier } from "../components/MarkdownDossier";
import type { DemoScenarioMeta, DetectionResponse } from "../types/canopy";

interface Props {
  selectedObsId: string | null;
  onSelectObs: (obsId: string) => void;
}

export function LiveTriage({ selectedObsId }: Props) {
  const [scenarios, setScenarios] = useState<DemoScenarioMeta[]>([]);
  const [activeScenarioId, setActiveScenarioId] = useState<string | null>(null);
  const [det, setDet] = useState<DetectionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [uploadOpen, setUploadOpen] = useState(false);

  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [siteId, setSiteId] = useState("NILGIRI_S01");
  const [elevation, setElevation] = useState("2150");
  const [habitat, setHabitat] = useState("Shola Montane Forest");

  useEffect(() => {
    canopyApi.getDemoScenarios().then((list) => {
      setScenarios(list);
      if (!selectedObsId && list.length > 0) {
        runDemo(list[0].scenario_id);
      }
    }).catch(() => {});
  }, []);

  useEffect(() => {
    if (selectedObsId) {
      setLoading(true);
      setErr(null);
      setActiveScenarioId(null);
      canopyApi.getObservation(selectedObsId)
        .then(setDet)
        .catch((e) => setErr(String(e)))
        .finally(() => setLoading(false));
    }
  }, [selectedObsId]);

  const runDemo = async (scenarioId: string) => {
    setLoading(true);
    setErr(null);
    setActiveScenarioId(scenarioId);
    try {
      const res = await canopyApi.runDemoScenario(scenarioId);
      setDet(res);
    } catch (e) {
      setErr(String(e));
    } finally {
      setLoading(false);
    }
  };

  const handleAnalyze = async () => {
    if (!audioFile && !imageFile) {
      setErr("Attach an audio clip, camera-trap photo, or both.");
      return;
    }
    setLoading(true);
    setErr(null);
    setActiveScenarioId(null);
    try {
      const fd = new FormData();
      if (audioFile) fd.append("audio", audioFile);
      if (imageFile) fd.append("image", imageFile);
      fd.append(
        "metadata_json",
        JSON.stringify({
          site_id: siteId,
          elevation_m: Number(elevation) || 1800,
          habitat,
          captured_at: new Date().toISOString(),
        })
      );
      const res = await canopyApi.analyzeMedia(fd);
      setDet(res);
      setUploadOpen(false);
    } catch (e) {
      setErr(String(e));
    } finally {
      setLoading(false);
    }
  };

  const audioEvents = (det?.sub_events || []).filter((e) => e.modality === "AUDIO_BAND");
  const roiEvents = (det?.sub_events || []).filter((e) => e.modality === "VISION_ROI");
  const activeScenario = scenarios.find((s) => s.scenario_id === activeScenarioId);
  const d95 = det?.xai_evidence.ood_threshold_d95 ?? 2.45;
  const oodRatio = det ? Math.min(100, (det.ood_distance / Math.max(d95 * 1.5, 1)) * 100) : 0;
  const d95MarkerPct = Math.min(95, (d95 / Math.max(d95 * 1.5, 1)) * 100);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Guided 1-Click Scenario Story Strip + Collapsible Upload Toggle */}
      <div className="panel" style={{ padding: "12px 16px", display: "flex", flexDirection: "column", gap: 10 }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 7, flexWrap: "wrap" }}>
            <span style={{ fontSize: 11.5, fontWeight: 700, color: "var(--emerald)", display: "inline-flex", alignItems: "center", gap: 5, marginRight: 4 }}>
              <Sparkles size={13} /> DEMO PLAYLIST
            </span>
            {scenarios.map((sc) => {
              const isActive = sc.scenario_id === activeScenarioId;
              return (
                <button
                  key={sc.scenario_id}
                  type="button"
                  className="btn"
                  style={{
                    padding: "5px 11px",
                    fontSize: 12,
                    borderColor: isActive ? "var(--emerald)" : undefined,
                    background: isActive ? "var(--emerald-dim)" : undefined,
                    color: isActive ? "var(--emerald)" : undefined,
                  }}
                  onClick={() => runDemo(sc.scenario_id)}
                  title={sc.short_description}
                >
                  <Play size={11} /> {sc.pill_label}
                </button>
              );
            })}
          </div>
          <button type="button" className="btn" style={{ padding: "5px 11px", fontSize: 12 }} onClick={() => setUploadOpen((v) => !v)}>
            <Upload size={12} /> Upload Custom Media {uploadOpen ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
          </button>
        </div>

        {activeScenario && (
          <div style={{ fontSize: 12, color: "var(--text-muted)", display: "flex", justifyContent: "space-between", borderTop: "1px solid var(--border)", paddingTop: 8 }}>
            <span>{activeScenario.short_description}</span>
            <span className="mono" style={{ color: "var(--text-subtle)" }}>Expected: {activeScenario.expected_gate}</span>
          </div>
        )}

        {uploadOpen && (
          <div className="card" style={{ display: "grid", gridTemplateColumns: "1fr 1fr 160px 110px 160px auto", gap: 10, alignItems: "end" }}>
            <div>
              <label>Wildlife Audio (.wav/.mp3/.flac/.m4a)</label>
              <input type="file" accept="audio/*" onChange={(e) => setAudioFile(e.target.files?.[0] || null)} />
            </div>
            <div>
              <label>Camera-Trap Image (.jpg/.png/.webp)</label>
              <input type="file" accept="image/*" onChange={(e) => setImageFile(e.target.files?.[0] || null)} />
            </div>
            <div>
              <label>Sensor Site</label>
              <select value={siteId} onChange={(e) => setSiteId(e.target.value)}>
                <option value="NILGIRI_S01">S01 · Mukurthi 2250m</option>
                <option value="NILGIRI_S02">S02 · Bhavani 2080m</option>
                <option value="NILGIRI_S03">S03 · Avalanche 1960m</option>
                <option value="NILGIRI_S04">S04 · Coonoor 1480m</option>
                <option value="NILGIRI_S05">S05 · Mudumalai 920m</option>
                <option value="NILGIRI_S06">S06 · Moyar 580m</option>
              </select>
            </div>
            <div>
              <label>Elev (m)</label>
              <input type="number" value={elevation} onChange={(e) => setElevation(e.target.value)} />
            </div>
            <div>
              <label>Habitat Zone</label>
              <input value={habitat} onChange={(e) => setHabitat(e.target.value)} />
            </div>
            <button type="button" className="btn btn-primary" disabled={loading} onClick={handleAnalyze}>
              {loading ? "Running..." : "Analyze"}
            </button>
          </div>
        )}
      </div>

      {err && <div className="pill threat">{err}</div>}

      {/* Primary Stage: 58% Evidence Theater | 42% Adjudication Console */}
      {det ? (
        <div className="triage-split">
          {/* LEFT: Evidence Theater */}
          <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <h3 className="panel-title">
              <span>Multimodal Evidence Theater</span>
              <span className="mono" style={{ fontSize: 10.5 }}>
                {det.obs_id} · {det.site_id} ({det.elevation_m}m) · {det.modality_mode}
              </span>
            </h3>
            <InteractiveSpectrogram
              audioUrl={det.audio_url}
              spectrogramUrl={det.spectrogram_url}
              pcenUrl={det.pcen_spectrogram_url}
              audioDiag={det.xai_evidence.audio_diagnostics}
              audioEvents={audioEvents}
            />
            <ClaheDehazeViewer
              imageUrl={det.image_url}
              dehazedUrl={det.dehazed_image_url}
              visionDiag={det.xai_evidence.vision_diagnostics}
              roiEvents={roiEvents}
            />
          </div>

          {/* RIGHT: Open-Set Adjudication Console */}
          <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <h3 className="panel-title">
              <span>Open-Set Adjudication &amp; XAI</span>
              <span className="mono" style={{ fontSize: 10.5 }}>{loading ? "Refreshing..." : det.source_split.toUpperCase()}</span>
            </h3>

            {/* 4-Way Gate Hero */}
            <div
              className="card"
              style={{
                borderColor:
                  det.gate_status === "KNOWN_SPECIES"
                    ? "rgba(16,185,129,0.45)"
                    : det.gate_status === "UNFAMILIAR_BIOLOGICAL"
                      ? "rgba(6,182,212,0.45)"
                      : det.gate_status === "NOISE_ARTEFACT"
                        ? "rgba(148,163,184,0.38)"
                        : "rgba(245,158,11,0.45)",
              }}
            >
              <GateBadge gate={det.gate_status} substatus={det.gate_substatus} />
              <div className="font-display" style={{ marginTop: 8, fontSize: 20, fontWeight: 700, lineHeight: 1.2 }}>
                {det.predicted_common_name || det.predicted_taxon || det.taxonomic_backoff_label || "Rejected / Unclassified Signal"}
              </div>
              {det.predicted_taxon && (
                <div style={{ fontSize: 12.5, color: "var(--text-muted)", fontStyle: "italic", marginTop: 2 }}>
                  {det.predicted_taxon}
                </div>
              )}
            </div>

            {/* KPIs + OOD vs d95 Threshold */}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1.2fr", gap: 10 }}>
              <div className="card">
                <div style={{ fontSize: 10, color: "var(--text-subtle)", fontWeight: 600 }}>PRIORITY</div>
                <div className="kpi-value" style={{ fontSize: 22, color: det.priority_score > 65 ? "var(--amber)" : "var(--emerald)" }}>
                  {det.priority_score.toFixed(1)}
                </div>
              </div>
              <div className="card">
                <div style={{ fontSize: 10, color: "var(--text-subtle)", fontWeight: 600 }}>CONFIDENCE</div>
                <div className="kpi-value" style={{ fontSize: 22 }}>
                  {(det.confidence * 100).toFixed(0)}%
                </div>
              </div>
              <div className="card">
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "var(--text-subtle)", fontWeight: 600 }}>
                  <span>OOD / d95</span>
                  <span className="mono">{det.ood_distance.toFixed(2)} / {d95.toFixed(2)}</span>
                </div>
                <div style={{ position: "relative", height: 9, borderRadius: 999, background: "var(--bg-root)", border: "1px solid var(--border)", marginTop: 10, overflow: "hidden" }}>
                  <div
                    style={{
                      width: `${oodRatio}%`,
                      height: "100%",
                      background: det.ood_distance > d95 ? "var(--cyan)" : "var(--emerald)",
                      transition: "width 240ms ease",
                    }}
                  />
                  <div title="d95 Open-Set Threshold" style={{ position: "absolute", top: 0, bottom: 0, left: `${d95MarkerPct}%`, width: 2, background: "#f59e0b" }} />
                </div>
                <div className="mono" style={{ fontSize: 9.5, color: det.ood_distance > d95 ? "var(--cyan)" : "var(--emerald)", marginTop: 3 }}>
                  {det.ood_distance > d95 ? "Outside d95 envelope" : "Inside known envelope"}
                </div>
              </div>
            </div>

            {/* Evidence Tug-of-War Balance */}
            <div className="card" style={{ display: "flex", flexDirection: "column", gap: 9 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontSize: 12, fontWeight: 600 }}>Evidence Tug-of-War (Modality Reliability)</span>
                <span className="pill mono" style={{ fontSize: 10 }}>
                  P_e: {det.xai_evidence.metadata_skipped ? "SKIPPED" : `${(det.eco_plausibility * 100).toFixed(0)}%`}
                </span>
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                    <span style={{ color: "var(--cyan)" }}>Audio αₐ</span>
                    <span className="mono">{(det.audio_reliability * 100).toFixed(0)}%</span>
                  </div>
                  <div className="metric-bar-bg">
                    <div className="metric-bar-fill" style={{ width: `${det.audio_reliability * 100}%`, background: "var(--cyan)" }} />
                  </div>
                </div>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                    <span style={{ color: "var(--emerald)" }}>Vision αᵥ</span>
                    <span className="mono">{(det.vision_reliability * 100).toFixed(0)}%</span>
                  </div>
                  <div className="metric-bar-bg">
                    <div className="metric-bar-fill" style={{ width: `${det.vision_reliability * 100}%`, background: "var(--emerald)" }} />
                  </div>
                </div>
              </div>

              {det.xai_evidence.metadata_skipped && (
                <div style={{ fontSize: 11, color: "var(--text-subtle)" }}>
                  Metadata unavailable — ecological plausibility check skipped.
                </div>
              )}

              {det.conflict_flag && det.conflict_reason && (
                <div className="pill ambiguous" style={{ whiteSpace: "normal", borderRadius: 8, padding: "8px 10px", lineHeight: 1.4 }}>
                  <AlertTriangle size={14} style={{ flexShrink: 0 }} />
                  <span>{det.conflict_reason}</span>
                </div>
              )}
            </div>

            {/* Vertical Hierarchical Taxonomic Backoff Stepper */}
            {det.xai_evidence.taxonomic_backoff_chain.length > 0 && (
              <div className="card">
                <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 8 }}>Hierarchical Taxonomic Backoff</div>
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  {det.xai_evidence.taxonomic_backoff_chain.map((node) => (
                    <div key={node.rank} style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) 74px 46px", gap: 8, alignItems: "center", fontSize: 11.5 }}>
                      <span style={{ display: "flex", alignItems: "flex-start", gap: 6, lineHeight: 1.35 }}>
                        <span style={{ flexShrink: 0, marginTop: 1 }}>
                          {node.passed ? <CheckCircle2 size={13} color="#10b981" /> : <ShieldAlert size={13} color="#64748b" />}
                        </span>
                        <span>
                          <strong className="mono" style={{ fontSize: 10, color: node.passed ? "var(--emerald)" : "var(--text-subtle)", marginRight: 5 }}>{node.rank}</strong>
                          <span style={{ color: node.passed ? "var(--text-main)" : "var(--text-muted)" }}>{node.label}</span>
                        </span>
                      </span>
                      <div className="metric-bar-bg" style={{ marginTop: 0 }}>
                        <div
                          className="metric-bar-fill"
                          style={{
                            width: `${Math.min(100, Math.max(0, node.score * 100))}%`,
                            background: node.passed ? "var(--emerald)" : "var(--text-subtle)",
                          }}
                        />
                      </div>
                      <span className="mono" style={{ textAlign: "right", fontSize: 11 }}>{node.score.toFixed(3)}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Properly Rendered Markdown Scientific Dossier */}
            <div className="card">
              <MarkdownDossier text={det.dossier_text || ""} source={det.dossier_source} />
            </div>
          </div>
        </div>
      ) : (
        <div className="panel" style={{ color: "var(--text-muted)", fontSize: 13, padding: 32, textAlign: "center" }}>
          <FileAudio size={22} style={{ marginBottom: 6 }} />
          <div>Select a scenario from the Demo Playlist or upload custom audio/imagery to begin.</div>
        </div>
      )}
    </div>
  );
}
