import { useEffect, useState } from "react";
import { FileUp, Lock, Send, Upload, X, Zap } from "lucide-react";
import { canopyApi } from "../api/client";
import type { MissionTaskSummary } from "../types/canopy";

interface Props {
  open: boolean;
  onClose: () => void;
  frozenEvalMode?: boolean | null;
}

interface DropResultItem {
  item_id?: string;
  item_type?: string;
  gate_status?: string | null;
  gate_substatus?: string | null;
  predicted_taxon?: string | null;
  taxonomic_backoff_label?: string | null;
  answer_text?: string | null;
  confidence?: number | null;
}

interface CitationItem {
  source_type?: string;
  ref_id?: string;
  summary?: string;
}

export function MissionPanelSlot({ open, onClose, frozenEvalMode }: Props) {
  const [tab, setTab] = useState<"QA" | "DROP" | "HOTSWAP" | "LOG">("QA");
  const [question, setQuestion] = useState("");
  const [qaResult, setQaResult] = useState<Record<string, unknown> | null>(null);
  const [dropFile, setDropFile] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [dropRes, setDropRes] = useState<Record<string, unknown> | null>(null);
  const [tasks, setTasks] = useState<MissionTaskSummary[]>([]);
  const [logErr, setLogErr] = useState<string | null>(null);
  const [logLoading, setLogLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const [protoName, setProtoName] = useState("");
  const [protoSci, setProtoSci] = useState("");
  const [protoFamily, setProtoFamily] = useState("");
  const [protoOrder, setProtoOrder] = useState("");
  const [protoRes, setProtoRes] = useState<string | null>(null);

  useEffect(() => {
    if (open && tab === "LOG") {
      setLogLoading(true);
      setLogErr(null);
      canopyApi
        .getMissionTasks()
        .then((r) => setTasks(r.items))
        .catch((e) => setLogErr(e instanceof Error ? e.message : String(e)))
        .finally(() => setLogLoading(false));
    }
  }, [open, tab]);

  if (!open) return null;

  const switchTab = (next: "QA" | "DROP" | "HOTSWAP" | "LOG") => {
    setErr(null);
    setTab(next);
  };

  const handleSolve = async () => {
    if (question.trim().length < 3) return;
    setBusy(true);
    setErr(null);
    try {
      setQaResult(await canopyApi.solveMission({ question_text: question.trim() }));
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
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
      setDropRes(await canopyApi.evaluateDropFile(fd));
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const hotSwapValid =
    protoName.trim().length > 0 &&
    protoSci.trim().length > 0 &&
    protoFamily.trim().length > 0 &&
    protoOrder.trim().length > 0;

  const handleHotSwap = async () => {
    if (!hotSwapValid) return;
    setBusy(true);
    setErr(null);
    setProtoRes(null);
    try {
      const cleanSci = protoSci.trim().replace(/\s+/g, "_").toUpperCase().replace(/[^A-Z0-9_-]/g, "");
      const tid = `SP_HOT_${(cleanSci || "CUSTOM").slice(0, 14)}`;
      const res = await canopyApi.registerPrototype({
        taxon_id: tid,
        scientific_name: protoSci.trim(),
        common_name: protoName.trim(),
        taxonomic_order: protoOrder.trim(),
        taxonomic_family: protoFamily.trim(),
        taxonomic_genus: protoSci.trim().split(/\s+/)[0] || protoFamily.trim(),
      });
      setProtoRes(`Registered ${String(res.scientific_name)} zero-shot into BioCLIP bank (${tid}).`);
    } catch (e) {
      setProtoRes(null);
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const checksum = qaResult ? String(qaResult.model_state_checksum || "").trim().slice(0, 10) : "";
  const reasoningMode = qaResult ? String(qaResult.reasoning_mode || "OFFLINE") : "";
  const citations = qaResult && Array.isArray(qaResult.citations) ? (qaResult.citations as CitationItem[]) : [];
  const fallbackUsed = Boolean(qaResult?.fallback_used);

  const gateSummaryEntries =
    dropRes && dropRes.gate_summary && typeof dropRes.gate_summary === "object"
      ? Object.entries(dropRes.gate_summary as Record<string, number>)
      : [];
  const dropResults = dropRes && Array.isArray(dropRes.results) ? (dropRes.results as DropResultItem[]) : [];

  const badgeLabel =
    tab === "HOTSWAP"
      ? "Zero-Shot Prototype Bank Mutation (No Retraining)"
      : tab === "DROP"
        ? "Drop Eval Runs Under Frozen Weights (CANOPY_EVAL_FROZEN=1)"
        : frozenEvalMode === true
          ? "Zero-Train Frozen Eval Mode Verified"
          : frozenEvalMode === false
            ? "Standard Inference Mode (Live Server)"
            : "Offline Mission & Telemetry Slot";
  const badgeCls = tab === "HOTSWAP" ? "ambiguous" : frozenEvalMode === false ? "unfamiliar" : "known";

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div
        className="drawer-panel"
        role="dialog"
        aria-modal="true"
        aria-label="12 AM Mission and Drop Slot"
        onClick={(e) => e.stopPropagation()}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
          <div>
            <div className="font-display" style={{ fontWeight: 700, fontSize: 18, display: "flex", alignItems: "center", gap: 8 }}>
              <Zap size={17} color="#f59e0b" /> 12 AM Mission &amp; Drop Slot
            </div>
            <div className={`pill ${badgeCls} mono`} style={{ fontSize: 10, marginTop: 6 }}>
              <Lock size={10} /> {badgeLabel}
            </div>
          </div>
          <button type="button" className="btn" style={{ padding: "5px 8px" }} onClick={onClose} title="Close (Esc)"><X size={15} /></button>
        </div>

        <div style={{ display: "flex", gap: 4, background: "var(--bg-root)", padding: 4, borderRadius: 9, border: "1px solid var(--border)" }}>
          {(["QA", "DROP", "HOTSWAP", "LOG"] as const).map((t) => (
            <button key={t} type="button" className={`nav-btn ${tab === t ? "active" : ""}`} style={{ flex: 1, justifyContent: "center", fontSize: 11.5 }} onClick={() => switchTab(t)}>
              {t === "QA" && "Q&A"}
              {t === "DROP" && "Drop Eval"}
              {t === "HOTSWAP" && "Hot-Swap"}
              {t === "LOG" && "History"}
            </button>
          ))}
        </div>

        {err && <div className="pill threat" style={{ whiteSpace: "normal", borderRadius: 8, padding: "7px 10px" }}>{err}</div>}

        {tab === "QA" && (
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <label>Structured Telemetry / Biodiversity Question</label>
            <textarea
              rows={4}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="e.g. A vocalization at 2200 Hz in Shola Montane Forest at 2100m has high novelty distance and low known similarity. What gate status should it receive?"
            />
            <button type="button" className="btn btn-primary" disabled={busy || question.trim().length < 3} onClick={handleSolve}>
              <Send size={13} /> {busy ? "Solving..." : "Solve with Frozen Math + EcoReasoner"}
            </button>
            {qaResult && (
              <div className="panel" style={{ fontSize: 12.5, display: "flex", flexDirection: "column", gap: 8 }}>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                  <span className="pill known mono" style={{ fontSize: 10 }}>
                    {checksum ? `${reasoningMode} · ${checksum}` : reasoningMode}
                  </span>
                  {fallbackUsed && (
                    <span className="pill ambiguous mono" style={{ fontSize: 10 }}>Offline Fallback</span>
                  )}
                </div>
                <p style={{ margin: 0, lineHeight: 1.55 }}>{String(qaResult.answer_summary ?? "")}</p>
                {citations.length > 0 && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 4, borderTop: "1px solid var(--border)", paddingTop: 6 }}>
                    <div className="mono" style={{ fontSize: 10, color: "var(--text-subtle)" }}>CITATIONS ({citations.length})</div>
                    {citations.slice(0, 6).map((c, idx) => (
                      <div key={idx} className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                        [{c.source_type || "REF"}] {c.ref_id || ""} {c.summary ? `— ${c.summary}` : ""}
                      </div>
                    ))}
                  </div>
                )}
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
              <input
                type="file"
                accept=".csv,.json,.jsonl,.parquet"
                onChange={(e) => setDropFile(e.target.files?.[0] || null)}
                style={{ maxWidth: 260, margin: "0 auto" }}
              />
            </div>
            <button type="button" className="btn btn-primary" disabled={busy || !dropFile} onClick={handleDropUpload}>
              <Upload size={13} /> {busy ? "Evaluating..." : "Run Frozen Zero-Train Evaluation"}
            </button>
            {dropRes && (
              <div className="panel" style={{ fontSize: 12, display: "flex", flexDirection: "column", gap: 8 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6 }}>
                  <span><strong>Items Processed:</strong> <span className="mono">{String(dropRes.items_processed ?? dropResults.length)}</span></span>
                  {Boolean(dropRes.model_state_checksum) && (
                    <span className="mono" style={{ fontSize: 10.5, color: "var(--text-subtle)" }}>
                      Checksum: {String(dropRes.model_state_checksum).slice(0, 12)}
                    </span>
                  )}
                </div>

                {gateSummaryEntries.length > 0 && (
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    {gateSummaryEntries.map(([gate, count]) => (
                      <span
                        key={gate}
                        className={`pill mono ${
                          gate === "KNOWN_SPECIES"
                            ? "known"
                            : gate === "UNFAMILIAR_BIOLOGICAL"
                              ? "unfamiliar"
                              : gate === "AMBIGUOUS"
                                ? "ambiguous"
                                : "noise"
                        }`}
                        style={{ fontSize: 10 }}
                      >
                        {gate}: {count}
                      </span>
                    ))}
                  </div>
                )}

                {dropResults.length > 0 && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 6, maxHeight: 280, overflowY: "auto" }}>
                    {dropResults.map((row, idx) => (
                      <div key={row.item_id || idx} className="card" style={{ padding: "8px 10px", fontSize: 11.5 }}>
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                          <strong className="mono">{row.item_id || `ITEM-${idx + 1}`}</strong>
                          <div style={{ display: "flex", gap: 5, alignItems: "center" }}>
                            {row.gate_status && (
                              <span
                                className={`pill mono ${
                                  row.gate_status === "KNOWN_SPECIES"
                                    ? "known"
                                    : row.gate_status === "UNFAMILIAR_BIOLOGICAL"
                                      ? "unfamiliar"
                                      : row.gate_status === "AMBIGUOUS"
                                        ? "ambiguous"
                                        : "noise"
                                }`}
                                style={{ fontSize: 9.5 }}
                              >
                                {row.gate_status}
                              </span>
                            )}
                            {row.confidence != null && (
                              <span className="mono" style={{ fontSize: 10.5, color: "var(--text-subtle)" }}>
                                {(Number(row.confidence) * 100).toFixed(0)}%
                              </span>
                            )}
                          </div>
                        </div>
                        {(row.predicted_taxon || row.taxonomic_backoff_label || row.answer_text) && (
                          <div style={{ marginTop: 4, color: "var(--text-muted)", lineHeight: 1.4 }}>
                            {row.answer_text || row.predicted_taxon || row.taxonomic_backoff_label}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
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
            <button type="button" className="btn btn-primary" disabled={busy || !hotSwapValid} onClick={handleHotSwap} style={{ marginTop: 4 }}>
              Register Zero-Shot Prototype (No Retraining)
            </button>
            {protoRes && <div className="pill known" style={{ whiteSpace: "normal", borderRadius: 8, padding: 8 }}>{protoRes}</div>}
          </div>
        )}

        {tab === "LOG" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {logLoading ? (
              <div className="card" style={{ fontSize: 12, color: "var(--text-muted)" }}>Loading mission history...</div>
            ) : logErr ? (
              <div className="card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <div className="pill threat" style={{ whiteSpace: "normal", borderRadius: 8 }}>{logErr}</div>
                <button
                  type="button"
                  className="btn"
                  onClick={() => {
                    setLogLoading(true);
                    setLogErr(null);
                    canopyApi
                      .getMissionTasks()
                      .then((r) => setTasks(r.items))
                      .catch((e) => setLogErr(e instanceof Error ? e.message : String(e)))
                      .finally(() => setLogLoading(false));
                  }}
                >
                  Retry
                </button>
              </div>
            ) : tasks.length === 0 ? (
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
