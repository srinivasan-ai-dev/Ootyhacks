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

type ViewId = "TRIAGE" | "CLUSTERS" | "TRENDS" | "PRIORITY" | "PROVENANCE" | "GHOST";

export function App() {
  const [view, setView] = useState<ViewId>("TRIAGE");
  const [selectedObsId, setSelectedObsId] = useState<string | null>(null);
  const [missionOpen, setMissionOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    canopyApi.getHealth().then(setHealth).catch(() => {});
  }, []);

  const openObsInTriage = (obsId: string) => {
    setSelectedObsId(obsId);
    setView("TRIAGE");
  };

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand">
          <div className="brand-dot" />
          <div>
            <div className="brand-title">CANOPY-OS</div>
            <div className="brand-sub">Beyond the Canopy · Multimodal Open-Set Biodiversity Intelligence</div>
          </div>
        </div>

        <nav className="nav-tabs">
          <button type="button" className={`nav-btn ${view === "TRIAGE" ? "active" : ""}`} onClick={() => setView("TRIAGE")}>
            <Activity size={14} /> Live Triage
          </button>
          <button type="button" className={`nav-btn ${view === "CLUSTERS" ? "active" : ""}`} onClick={() => setView("CLUSTERS")}>
            <Compass size={14} /> Uncharted Clusters
          </button>
          <button type="button" className={`nav-btn ${view === "TRENDS" ? "active" : ""}`} onClick={() => setView("TRENDS")}>
            <Layers size={14} /> Ecological Trends
          </button>
          <button type="button" className={`nav-btn ${view === "PRIORITY" ? "active" : ""}`} onClick={() => setView("PRIORITY")}>
            <ListOrdered size={14} /> Priority Queue
          </button>
          <button type="button" className={`nav-btn ${view === "PROVENANCE" ? "active" : ""}`} onClick={() => setView("PROVENANCE")}>
            <Award size={14} /> Provenance &amp; Eval
          </button>
          <button type="button" className={`nav-btn ${view === "GHOST" ? "active" : ""}`} onClick={() => setView("GHOST")}>
            <TrendingDown size={14} /> Ghost Population
          </button>
        </nav>

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          {health && (
            <span className={`pill mono ${health.offline_mode ? "ambiguous" : "known"}`}>
              {health.offline_mode && <WifiOff size={11} />}
              {health.active_species_prototypes} Taxa · {health.observation_count} Obs
            </span>
          )}
          <button type="button" className="mission-btn" onClick={() => setMissionOpen(true)}>
            <Zap size={14} /> 12 AM Mission Slot
          </button>
        </div>
      </header>

      <main className="main-content">
        {view === "TRIAGE" && <LiveTriage selectedObsId={selectedObsId} onSelectObs={setSelectedObsId} />}
        {view === "CLUSTERS" && <DiscoveryClusters onOpenObs={openObsInTriage} />}
        {view === "TRENDS" && <EcologicalTrends onOpenObs={openObsInTriage} />}
        {view === "PRIORITY" && <PriorityQueue onOpenObs={openObsInTriage} />}
        {view === "PROVENANCE" && <ProvenanceEval />}
        {view === "GHOST" && <GhostPopulation />}
      </main>

      <MissionPanelSlot open={missionOpen} onClose={() => setMissionOpen(false)} />
    </div>
  );
}

export default App;

