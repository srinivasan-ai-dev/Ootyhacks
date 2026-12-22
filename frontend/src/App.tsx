import { useEffect, useState } from "react";
import { Activity, Award, Compass, Layers, ListOrdered, TrendingDown, WifiOff, Zap } from "lucide-react";
import { canopyApi } from "./api/client";
import { MissionPanelSlot } from "./components/MissionPanelSlot";
import { DiscoveryClusters } from "./pages/DiscoveryClusters";
import { EcologicalTrends } from "./pages/EcologicalTrends";
import { GhostPopulation } from "./pages/GhostPopulation";
import { LiveTriage } from "./pages/LiveTriage";
import { PriorityQueue } from "./pages/PriorityQueue";
import { ProvenanceEval } from "./pages/ProvenanceEval";
import type { HealthResponse } from "./types/canopy";

type ViewId = "GHOST" | "TRIAGE" | "CLUSTERS" | "TRENDS" | "PRIORITY" | "PROVENANCE";

const NAV_ORDER: ViewId[] = ["TRIAGE", "GHOST", "CLUSTERS", "TRENDS", "PRIORITY", "PROVENANCE"];

export function App() {
  const [view, setView] = useState<ViewId>("TRIAGE");
  const [selectedObsId, setSelectedObsId] = useState<string | null>(null);
  const [missionOpen, setMissionOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [apiOffline, setApiOffline] = useState(false);

  useEffect(() => {
    canopyApi
      .getHealth()
      .then((h) => {
        setHealth(h);
        setApiOffline(false);
      })
      .catch(() => {
        setHealth(null);
        setApiOffline(true);
      });
  }, []);

  // Keyboard shortcuts: 1-6 switch tabs, M opens Mission Drawer, Esc closes
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target?.isContentEditable) return;
      if (e.key === "Escape") {
        setMissionOpen(false);
        return;
      }
      if (e.key.toLowerCase() === "m") {
        setMissionOpen((prev) => !prev);
        return;
      }
      const num = Number(e.key);
      if (num >= 1 && num <= 6) {
        setView(NAV_ORDER[num - 1]);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const openObsInTriage = (obsId: string) => {
    setSelectedObsId(obsId);
    setView("TRIAGE");
  };

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M2 16c3-5 6-5 9 0s6 5 11-4" />
              <path d="M2 20c4-4 7-4 10 0s6 3 10-3" opacity="0.55" />
              <circle cx="12" cy="7" r="2.5" />
            </svg>
          </div>
          <div>
            <div className="brand-title">CANOPY-OS</div>
            <div className="brand-sub">
              <span className="status-dot" />
              <span>Offline Biodiversity Intelligence</span>
            </div>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Main navigation">
          <button type="button" className={`nav-btn ${view === "TRIAGE" ? "active" : ""}`} onClick={() => setView("TRIAGE")}>
            <Activity size={13} /> Live Triage <span className="kbd-hint">1</span>
          </button>
          <button
            type="button"
            className={`nav-btn ghost-highlight ${view === "GHOST" ? "active" : ""}`}
            onClick={() => setView("GHOST")}
            title="12th-Hour Bonus Mission: Sampling-Bias Correction & MILP"
          >
            <TrendingDown size={13} /> Ghost Population <span className="kbd-hint">2</span>
          </button>
          <button type="button" className={`nav-btn ${view === "CLUSTERS" ? "active" : ""}`} onClick={() => setView("CLUSTERS")}>
            <Compass size={13} /> Clusters <span className="kbd-hint">3</span>
          </button>
          <button type="button" className={`nav-btn ${view === "TRENDS" ? "active" : ""}`} onClick={() => setView("TRENDS")}>
            <Layers size={13} /> Trends <span className="kbd-hint">4</span>
          </button>
          <button type="button" className={`nav-btn ${view === "PRIORITY" ? "active" : ""}`} onClick={() => setView("PRIORITY")}>
            <ListOrdered size={13} /> Priority <span className="kbd-hint">5</span>
          </button>
          <button type="button" className={`nav-btn ${view === "PROVENANCE" ? "active" : ""}`} onClick={() => setView("PROVENANCE")}>
            <Award size={13} /> Eval &amp; AI <span className="kbd-hint">6</span>
          </button>
        </nav>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
          {apiOffline ? (
            <span className="pill threat mono" style={{ fontSize: 10.5 }} title="Backend API unreachable at /api/health">
              <WifiOff size={11} /> API Offline
            </span>
          ) : health ? (
            <span className={`pill mono ${health.offline_mode ? "ambiguous" : "known"}`} style={{ fontSize: 10.5 }}>
              {health.offline_mode && <WifiOff size={11} />}
              {health.active_species_prototypes} Taxa · {health.observation_count} Obs
            </span>
          ) : null}
          <button type="button" className="mission-btn" onClick={() => setMissionOpen(true)} title="Open 12 AM Mission Drawer (Shortcut: M)">
            <Zap size={13} /> 12 AM Slot
          </button>
        </div>
      </header>

      <main key={view} className="main-content view-fade">
        {view === "TRIAGE" && <LiveTriage selectedObsId={selectedObsId} onSelectObs={setSelectedObsId} />}
        {view === "GHOST" && <GhostPopulation />}
        {view === "CLUSTERS" && <DiscoveryClusters onOpenObs={openObsInTriage} />}
        {view === "TRENDS" && <EcologicalTrends onOpenObs={openObsInTriage} />}
        {view === "PRIORITY" && <PriorityQueue onOpenObs={openObsInTriage} />}
        {view === "PROVENANCE" && <ProvenanceEval />}
      </main>

      <MissionPanelSlot open={missionOpen} onClose={() => setMissionOpen(false)} frozenEvalMode={health?.frozen_eval_mode ?? null} />
    </div>
  );
}

export default App;
