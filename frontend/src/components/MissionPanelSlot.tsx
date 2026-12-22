import { useEffect, useState } from "react";
import { FileUp, Lock, Send, Upload, X, Zap } from "lucide-react";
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
  const [dragOver, setDragOver] = useState(false);
  const [dropRes, setDropRes] = useState<Record<string, unknown> | null>(null);
  const [tasks, setTasks] = useState<MissionTaskSummary[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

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
    setBusy(true); setErr(null);
    try {
      setQaResult(await canopyApi.solveMission({ question_text: question }));
    } catch (e) { setErr(String(e)); } finally { setBusy(false); }
  };

  const handleDropUpload = async () => {
    if (!dropFile) return;
    setBusy(true); setErr(null);
    try {
      const fd = new FormData();
      fd.append("file", dropFile);
      fd.append("drop_name", dropFile.name);
      fd.append("input_mode", "MIXED_DROP");
      setDropRes(await canopyApi.evaluateDropFile(fd));
    } catch (e) { setErr(String(e)); } finally { setBusy(false); }
  };

  const handleHotSwap = async () => {
    if (!protoName || !protoSci || !protoFamily || !protoOrder) return;
    setBusy(true); setErr(null);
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
    } catch (e) { setErr(String(e)); } finally { setBusy(false); }
  };

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
          <div>
            <div className="font-display" style={{ fontWeight: 700, fontSize: 18, display: "flex", alignItems: "center", gap: 8 }}>
              <Zap size={17} color="#f59e0b" /> 12 AM Mission &amp; Drop Slot
            </div>
            <div className="pill known mono" style={{ fontSize: 10, marginTop: 6 }}>
              <Lock size={10} /> Zero-Train Frozen Eval Mode Verified
            </div>
          </div>
          <button type="button" className="btn" style={{ padding: "5px 8px" }} onClick={onClose} title="Close (Esc)"><X size={15} /></button>
        </div>

        <div style={{ display: "flex", gap: 4, background: "var(--bg-root)", padding: 4, borderRadius: 9, border: "1px solid var(--border)" }}>
          {(["QA", "DROP", "HOTSWAP", "LOG"] as const).map((t) => (
            <button key={t} type="button" className={`nav-btn ${tab === t ? "active" : ""}`} style={{ flex: 1, justifyContent: "center", fontSize: 11.5 }} onClick={() => setTab(t)}>
              {t === "QA" && "Q&A"}
              {t === "DROP" && "Drop Eval"}
              {t === "HOTSWAP" && "Hot-Swap"}
              {t === "LOG" && "History"}
            </button>
          ))}
        </div>

        {err && <div className="pill threat">{err}</div>}

        {tab === "QA" && (
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <label>Structured Telemetry / Biodiversity Question</label>
            <textarea
              rows={4}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="e.g. A vocalization at 2200 Hz in Shola Montane Forest at 2100m has high novelty distance and low known similarity. What gate status should it receive?"
            />
            <button type="button" className="btn btn-primary" disabled={busy} onClick={handleSolve}>
              <Send size={13} /> {busy ? "Solving..." : "Solve with Frozen Math + EcoReasoner"}
            </button>
            {qaResult && (
              <div className="panel" style={{ fontSize: 12.5 }}>
                <div className="pill known mono" style={{ fontSize: 10, marginBottom: 8 }}>
                  {String(qaResult.reasoning_mode)} · {String(qaResult.model_state_checksum || "").slice(0, 10)}
                </div>
                <p style={{ margin: 0, lineHeight: 1.55 }}>{String(qaResult.answer_summary)}</p>
              </div>
            )}
          </div>
        )}

        {tab === "DROP" && (
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div
              onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => { e.preventDefault(); setDragOver(false); if (e.dataTransfer.files[0]) setDropFile(e.dataTransfer.files[0]); }}
              style={{
                border: `2px dashed ${dragOver ? "var(--emerald)" : "var(--border-strong)"}`,
                background: dragOver ? "var(--emerald-dim)" : "var(--bg-root)",
                borderRadius: 10,
                padding: "22px 14px",
                textAlign: "center",
                transition: "all 150ms ease",
              }}
            >
              <FileUp size={24} color={dropFile ? "#10b981" : "#8aa3b0"} style={{ marginBottom: 6 }} />
              <div style={{ fontSize: 12.5, fontWeight: 600 }}>
                {dropFile ? dropFile.name : "Drag & drop CSV, JSON, JSONL, or Parquet"}
              </div>
              <div style={{ fontSize: 11, color: "var(--text-subtle)", margin: "4px 0 10px" }}>
                Runs strictly under CANOPY_EVAL_FROZEN=1
              </div>
              <input type="file" onChange={(e) => setDropFile(e.target.files?.[0] || null)} style={{ maxWidth: 260, margin: "0 auto" }} />
            </div>
            <button type="button" className="btn btn-primary" disabled={busy || !dropFile} onClick={handleDropUpload}>
              <Upload size={13} /> {busy ? "Evaluating..." : "Run Frozen Zero-Train Evaluation"}
            </button>
            {dropRes && (
              <div className="panel" style={{ fontSize: 12 }}>
                <div><strong>Items Processed:</strong> <span className="mono">{String(dropRes.items_processed)}</span></div>
                <div className="mono" style={{ fontSize: 10.5, color: "var(--text-subtle)", marginTop: 4 }}>
                  Checksum: {String(dropRes.model_state_checksum)}
                </div>
                <pre className="mono" style={{ fontSize: 11, overflowX: "auto", marginTop: 8, background: "var(--bg-root)", padding: 8, borderRadius: 6 }}>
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
            <button type="button" className="btn btn-primary" disabled={busy} onClick={handleHotSwap} style={{ marginTop: 4 }}>
              Register Zero-Shot Prototype (No Retraining)
            </button>
            {protoRes && <div className="pill known" style={{ whiteSpace: "normal", borderRadius: 8, padding: 8 }}>{protoRes}</div>}
          </div>
        )}

        {tab === "LOG" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {tasks.length === 0 ? (
              <div className="card" style={{ fontSize: 12, color: "var(--text-muted)" }}>No mission tasks executed yet.</div>
            ) : (
              tasks.map((t) => (
                <div key={t.task_id} className="card" style={{ fontSize: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                    <strong style={{ fontSize: 12.5 }}>{t.title}</strong>
                    <span className="pill known mono" style={{ fontSize: 9.5 }}>{t.status}</span>
                  </div>
                  <p style={{ margin: "6px 0 0", color: "var(--text-muted)", lineHeight: 1.45 }}>{t.answer_summary}</p>
                </div>
              ))
            )}
          </div>
        )}
      </div>
    </div>
  );
}
