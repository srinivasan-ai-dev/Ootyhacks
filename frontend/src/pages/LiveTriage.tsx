import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, FileAudio, Play, ShieldAlert, Sparkles, Upload } from "lucide-react";
import { canopyApi } from "../api/client";
import { ClaheDehazeViewer } from "../components/ClaheDehazeViewer";
import { GateBadge } from "../components/GateBadge";
import { InteractiveSpectrogram } from "../components/InteractiveSpectrogram";
import type { DemoScenarioMeta, DetectionResponse } from "../types/canopy";

interface Props {
  selectedObsId: string | null;
  onSelectObs: (obsId: string) => void;
}

export function LiveTriage({ selectedObsId }: Props) {
  const [scenarios, setScenarios] = useState<DemoScenarioMeta[]>([]);
  const [det, setDet] = useState<DetectionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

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
      canopyApi.getObservation(selectedObsId)
        .then(setDet)
        .catch((e) => setErr(String(e)))
        .finally(() => setLoading(false));
    }
  }, [selectedObsId]);

  const runDemo = async (scenarioId: string) => {
    setLoading(true);
    setErr(null);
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
    } catch (e) {
      setErr(String(e));
    } finally {
      setLoading(false);
    }
  };

  const audioEvents = (det?.sub_events || []).filter((e) => e.modality === "AUDIO_BAND");
  const roiEvents = (det?.sub_events || []).filter((e) => e.modality === "VISION_ROI");

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* 1-Click Scenario Bar */}
      <div className="panel" style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", padding: "10px 14px" }}>
        <span style={{ fontSize: 12, fontWeight: 700, color: "var(--emerald)", marginRight: 6 }}>
          <Sparkles size={14} style={{ verticalAlign: "middle" }} /> 1-Click Scenarios:
        </span>
        {scenarios.map((sc) => (
          <button
            key={sc.scenario_id}
            type="button"
            className="btn"
            style={{ padding: "5px 10px", fontSize: 12 }}
            onClick={() => runDemo(sc.scenario_id)}
            title={sc.short_description}
          >
            <Play size={11} /> {sc.pill_label}
          </button>
        ))}
        {scenarios.length === 0 && (
          <span style={{ fontSize: 12, color: "var(--text-muted)" }}>
            Run seed script or upload media below to analyze live.
          </span>
        )}
      </div>

      {err && <div className="pill threat">{err}</div>}

      <div className="grid-3">
        {/* LEFT: Multimodal Ingest */}
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <h3 className="panel-title">Multimodal Field Input</h3>
          <div>
            <label>Wildlife Audio (.wav / .mp3 / .flac / .m4a)</label>
            <input type="file" accept="audio/*" onChange={(e) => setAudioFile(e.target.files?.[0] || null)} />
          </div>
          <div>
            <label>Camera-Trap Image (.jpg / .png / .webp)</label>
            <input type="file" accept="image/*" onChange={(e) => setImageFile(e.target.files?.[0] || null)} />
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            <div>
              <label>Sensor Site</label>
              <select value={siteId} onChange={(e) => setSiteId(e.target.value)}>
                <option value="NILGIRI_S01">NILGIRI_S01 (Mukurthi 2250m)</option>
                <option value="NILGIRI_S02">NILGIRI_S02 (Bhavani 2080m)</option>
                <option value="NILGIRI_S03">NILGIRI_S03 (Avalanche 1960m)</option>
                <option value="NILGIRI_S04">NILGIRI_S04 (Coonoor 1480m)</option>
                <option value="NILGIRI_S05">NILGIRI_S05 (Mudumalai 920m)</option>
                <option value="NILGIRI_S06">NILGIRI_S06 (Moyar 580m)</option>
              </select>
            </div>
            <div>
              <label>Elevation (m)</label>
              <input type="number" value={elevation} onChange={(e) => setElevation(e.target.value)} />
            </div>
          </div>
          <div>
            <label>Habitat Zone</label>
            <input value={habitat} onChange={(e) => setHabitat(e.target.value)} />
          </div>
          <button type="button" className="btn btn-primary" disabled={loading} onClick={handleAnalyze}>
            <Upload size={14} /> {loading ? "Running Inference..." : "Analyze Observation"}
          </button>

          {det && (
            <div className="card" style={{ fontSize: 12, display: "flex", flexDirection: "column", gap: 6 }}>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <span style={{ color: "var(--text-muted)" }}>Observation ID</span>
                <span className="mono">{det.obs_id}</span>
              </div>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <span style={{ color: "var(--text-muted)" }}>Modality Mode</span>
                <span className="pill mono">{det.modality_mode}</span>
              </div>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <span style={{ color: "var(--text-muted)" }}>Site / Elevation</span>
                <span className="mono">{det.site_id} · {det.elevation_m}m</span>
              </div>
            </div>
          )}
        </div>

        {/* CENTER: Spectrogram + Camera-Trap Visual Proof */}
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {det ? (
            <>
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
            </>
          ) : (
            <div className="panel" style={{ color: "var(--text-muted)", fontSize: 13 }}>
              <FileAudio size={18} /> Select a scenario or upload audio/imagery to inspect evidence.
            </div>
          )}
        </div>

        {/* RIGHT: 4-Way Gate, Taxonomic Backoff, Evidence Tug-of-War & Dossier */}
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <h3 className="panel-title">Open-Set Adjudication & XAI</h3>
          {det ? (
            <>
              <div>
                <GateBadge gate={det.gate_status} substatus={det.gate_substatus} />
                <div style={{ marginTop: 8, fontSize: 18, fontWeight: 700 }}>
                  {det.predicted_common_name || det.predicted_taxon || det.taxonomic_backoff_label || "Unclassified Signal"}
                </div>
                {det.predicted_taxon && (
                  <div style={{ fontSize: 12, color: "var(--text-muted)", fontStyle: "italic" }}>
                    {det.predicted_taxon}
                  </div>
                )}
              </div>

              {/* Priority & Conformal OOD KPIs */}
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8 }}>
                <div className="card">
                  <div style={{ fontSize: 10, color: "var(--text-muted)" }}>PRIORITY</div>
                  <div className="mono" style={{ fontSize: 18, fontWeight: 700, color: det.priority_score > 65 ? "var(--amber)" : "var(--emerald)" }}>
                    {det.priority_score.toFixed(1)}
                  </div>
                </div>
                <div className="card">
                  <div style={{ fontSize: 10, color: "var(--text-muted)" }}>CONFIDENCE</div>
                  <div className="mono" style={{ fontSize: 18, fontWeight: 700 }}>
                    {(det.confidence * 100).toFixed(0)}%
                  </div>
                </div>
                <div className="card">
                  <div style={{ fontSize: 10, color: "var(--text-muted)" }}>OOD / d95</div>
                  <div className="mono" style={{ fontSize: 14, fontWeight: 700 }}>
                    {det.ood_distance.toFixed(2)} / {det.xai_evidence.ood_threshold_d95.toFixed(2)}
                  </div>
                </div>
              </div>

              {/* Evidence Tug-of-War */}
              <div className="card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <div style={{ fontSize: 12, fontWeight: 600 }}>Evidence Tug-of-War (Modality Reliability)</div>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                    <span>Audio Reliability (alpha_a)</span>
                    <span className="mono">{(det.audio_reliability * 100).toFixed(0)}%</span>
                  </div>
                  <div className="metric-bar-bg">
                    <div className="metric-bar-fill" style={{ width: `${det.audio_reliability * 100}%`, background: "var(--cyan)" }} />
                  </div>
                </div>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                    <span>Vision Reliability (alpha_v)</span>
                    <span className="mono">{(det.vision_reliability * 100).toFixed(0)}%</span>
                  </div>
                  <div className="metric-bar-bg">
                    <div className="metric-bar-fill" style={{ width: `${det.vision_reliability * 100}%`, background: "var(--emerald)" }} />
                  </div>
                </div>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                    <span>Ecological Plausibility (P_e)</span>
                    <span className="mono">
                      {det.xai_evidence.metadata_skipped ? "SKIPPED (No Metadata)" : `${(det.eco_plausibility * 100).toFixed(0)}%`}
                    </span>
                  </div>
                  <div className="metric-bar-bg">
                    <div className="metric-bar-fill" style={{ width: `${det.eco_plausibility * 100}%`, background: det.eco_plausibility < 0.3 ? "var(--crimson)" : "var(--amber)" }} />
                  </div>
                </div>
                {det.conflict_flag && det.conflict_reason && (
                  <div className="pill ambiguous" style={{ whiteSpace: "normal", borderRadius: 8, padding: 8 }}>
                    <AlertTriangle size={14} style={{ flexShrink: 0 }} />
                    <span>{det.conflict_reason}</span>
                  </div>
                )}
              </div>

              {/* Hierarchical Taxonomic Backoff */}
              {det.xai_evidence.taxonomic_backoff_chain.length > 0 && (
                <div className="card">
                  <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>Hierarchical Taxonomic Backoff</div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                    {det.xai_evidence.taxonomic_backoff_chain.map((node) => (
                      <div key={node.rank} style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                        <span>
                          {node.passed ? <CheckCircle2 size={12} color="#10b981" style={{ verticalAlign: "middle" }} /> : <ShieldAlert size={12} color="#8aa3b0" style={{ verticalAlign: "middle" }} />}{" "}
                          <strong>{node.rank}:</strong> {node.label}
                        </span>
                        <span className="mono">{node.score.toFixed(3)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Grounded Dossier */}
              <div className="card" style={{ fontSize: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                  <strong>Grounded Scientific Dossier</strong>
                  <span className="pill mono">{det.dossier_source}</span>
                </div>
                <pre style={{ margin: 0, whiteSpace: "pre-wrap", fontFamily: "inherit", lineHeight: 1.5, color: "var(--text-muted)" }}>
                  {det.dossier_text}
                </pre>
              </div>
            </>
          ) : (
            <div style={{ color: "var(--text-muted)", fontSize: 12 }}>No active detection loaded.</div>
          )}
        </div>
      </div>
    </div>
  );
}

