import { useEffect, useState } from "react";
import { Lock, Send, Upload, X, Zap } from "lucide-react";
import { canopyApi } from "../api/client";
import type { MissionTaskSummary } from "../types/canopy";

interface Props {
  open: boolean;
  onClose: () => void;
}

export function MissionPanelSlot({ open, onClose }: Props) {
  const [tab, setTab] = useState<"QA" | "DROP" | "HOTSWAP" | "LOG">("QA");
  const [question, setQuestion] = useState("");
  const [qaResult, setQaResult] = useState<Record<string, unknown> | null>(null);
  const [dropFile, setDropFile] = useState<File | null>(null);
  const [dropRes, setDropRes] = useState<Record<string, unknown> | null>(null);
  const [tasks, setTasks] = useState<MissionTaskSummary[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  // Prototype hot-swap fields
  const [protoName, setProtoName] = useState("");
  const [protoSci, setProtoSci] = useState("");
  const [protoFamily, setProtoFamily] = useState("");
  const [protoOrder, setProtoOrder] = useState("");
  const [protoRes, setProtoRes] = useState<string | null>(null);

  useEffect(() => {
    if (open && tab === "LOG") {
      canopyApi.getMissionTasks().then((r) => setTasks(r.items)).catch(() => {});
    }
  }, [open, tab]);

  if (!open) return null;

  const handleSolve = async () => {
    if (!question.trim()) return;
    setBusy(true);
    setErr(null);
    try {
      const res = await canopyApi.solveMission({ question_text: question });
      setQaResult(res);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleDropUpload = async () => {
    if (!dropFile) return;
    setBusy(true);
    setErr(null);
    try {
      const fd = new FormData();
      fd.append("file", dropFile);
      fd.append("drop_name", dropFile.name);
      fd.append("input_mode", "MIXED_DROP");
      const res = await canopyApi.evaluateDropFile(fd);
      setDropRes(res);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleHotSwap = async () => {
    if (!protoName || !protoSci || !protoFamily || !protoOrder) return;
    setBusy(true);
    setErr(null);
    try {
      const tid = `SP_HOT_${protoSci.replace(/\s+/g, "_").toUpperCase().slice(0, 14)}`;
      const res = await canopyApi.registerPrototype({
        taxon_id: tid,
        scientific_name: protoSci,
        common_name: protoName,
        taxonomic_order: protoOrder,
        taxonomic_family: protoFamily,
        taxonomic_genus: protoSci.split(" ")[0] || protoFamily,
      });
      setProtoRes(`Registered ${String(res.scientific_name)} zero-shot into BioCLIP bank.`);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <div>
            <div style={{ fontWeight: 700, fontSize: 16, display: "flex", alignItems: "center", gap: 8 }}>
              <Zap size={16} color="#f59e0b" /> 12 AM Mission & Drop Slot
            </div>
            <div style={{ fontSize: 11, color: "var(--emerald)", display: "flex", alignItems: "center", gap: 5, marginTop: 3 }}>
              <Lock size={11} /> Zero-Train Frozen Eval Mode Ready (No test-set leakage)
            </div>
          </div>
          <button type="button" className="btn" onClick={onClose}><X size={15} /></button>
        </div>

        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {(["QA", "DROP", "HOTSWAP", "LOG"] as const).map((t) => (
            <button
              key={t}
              type="button"
              className={`nav-btn ${tab === t ? "active" : ""}`}
              onClick={() => setTab(t)}
            >
              {t === "QA" && "Question Solver"}
              {t === "DROP" && "Evaluate Drop"}
              {t === "HOTSWAP" && "Hot-Swap Species"}
              {t === "LOG" && "Mission History"}
            </button>
          ))}
        </div>

        {err && <div className="pill threat">{err}</div>}

        {tab === "QA" && (
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <label>Structured Telemetry / Biodiversity Mission Question</label>
            <textarea
              rows={4}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="e.g. At 2150m in Shola Grassland, sensor shows S_max=0.83 and P_e=0.08. Classify and explain."
            />
            <button type="button" className="btn btn-primary" disabled={busy} onClick={handleSolve}>
              <Send size={14} /> {busy ? "Solving..." : "Solve with Frozen Math + EcoReasoner"}
            </button>
            {qaResult && (
              <div className="panel" style={{ fontSize: 12 }}>
                <div className="pill known" style={{ marginBottom: 8 }}>
                  {String(qaResult.reasoning_mode)} · Checksum {String(qaResult.model_state_checksum || "").slice(0, 10)}
                </div>
                <p style={{ margin: "6px 0", lineHeight: 1.5 }}>{String(qaResult.answer_summary)}</p>
              </div>
            )}
          </div>
        )}

        {tab === "DROP" && (
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <label>Upload Judges&apos; Evaluation Drop (CSV, JSON, JSONL, Parquet)</label>
            <input type="file" onChange={(e) => setDropFile(e.target.files?.[0] || null)} />
            <button type="button" className="btn btn-primary" disabled={busy || !dropFile} onClick={handleDropUpload}>
              <Upload size={14} /> {busy ? "Evaluating (Frozen)..." : "Run Frozen Zero-Train Evaluation"}
            </button>
            {dropRes && (
              <div className="panel" style={{ fontSize: 12 }}>
                <div><strong>Items Processed:</strong> {String(dropRes.items_processed)}</div>
                <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 4 }}>
                  Checksum: {String(dropRes.model_state_checksum)}
                </div>
                <pre style={{ fontSize: 11, overflowX: "auto", marginTop: 8 }}>
                  {JSON.stringify(dropRes.gate_summary, null, 2)}
                </pre>
              </div>
            )}
          </div>
        )}

        {tab === "HOTSWAP" && (
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <label>Common Name</label>
            <input value={protoName} onChange={(e) => setProtoName(e.target.value)} placeholder="Jungle Owlet" />
            <label>Scientific Name</label>
            <input value={protoSci} onChange={(e) => setProtoSci(e.target.value)} placeholder="Glaucidium radiatum" />
            <label>Order</label>
            <input value={protoOrder} onChange={(e) => setProtoOrder(e.target.value)} placeholder="Strigiformes" />
            <label>Family</label>
            <input value={protoFamily} onChange={(e) => setProtoFamily(e.target.value)} placeholder="Strigidae" />
            <button type="button" className="btn btn-primary" disabled={busy} onClick={handleHotSwap}>
              Register Zero-Shot Prototype (No Retraining)
            </button>
            {protoRes && <div className="pill known">{protoRes}</div>}
          </div>
        )}

        {tab === "LOG" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {tasks.length === 0 ? (
              <div className="card" style={{ fontSize: 12, color: "var(--text-muted)" }}>No mission tasks executed yet.</div>
            ) : (
              tasks.map((t) => (
                <div key={t.task_id} className="card" style={{ fontSize: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <strong>{t.title}</strong>
                    <span className="pill mono">{t.status}</span>
                  </div>
                  <p style={{ margin: "6px 0", color: "var(--text-muted)" }}>{t.answer_summary}</p>
                </div>
              ))
            )}
          </div>
        )}
      </div>
    </div>
  );
}

