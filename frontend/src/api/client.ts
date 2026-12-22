import type {
  BenchmarkHistoryResponse,
  DemoScenarioMeta,
  DetectionResponse,
  DiscoveryClustersResponse,
  EcologicalAnalyticsResponse,
  HealthResponse,
  MissionTaskSummary,
  ObservationSummary,
  ProvenanceResponse,
} from "../types/canopy";

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const txt = await res.text();
    let msg = txt;
    try {
      const parsed = JSON.parse(txt) as { detail?: unknown; message?: unknown; error?: unknown };
      const detail = parsed.detail ?? parsed.message ?? parsed.error;
      if (typeof detail === "string" && detail.trim()) {
        msg = detail;
      } else if (Array.isArray(detail) && detail.length > 0) {
        msg = detail
          .map((item) => {
            if (typeof item === "string") return item;
            if (item && typeof item === "object" && "msg" in item) {
              const loc = "loc" in item && Array.isArray((item as { loc?: unknown }).loc)
                ? `${((item as { loc: unknown[] }).loc).join(".")}: `
                : "";
              return `${loc}${String((item as { msg: unknown }).msg)}`;
            }
            return JSON.stringify(item);
          })
          .join("; ");
      } else if (detail != null) {
        msg = String(detail);
      }
    } catch {
      // keep raw text fallback
    }
    throw new Error(`HTTP ${res.status}: ${msg || res.statusText}`);
  }
  return (await res.json()) as T;
}

export const canopyApi = {
  getHealth: () => reqJson<HealthResponse>("/api/health"),
  getDemoScenarios: () => reqJson<DemoScenarioMeta[]>("/api/demo/scenarios"),
  runDemoScenario: (scenarioId: string) =>
    reqJson<DetectionResponse>(`/api/demo/run/${encodeURIComponent(scenarioId)}`, { method: "POST" }),
  analyzeMedia: (form: FormData) =>
    reqJson<DetectionResponse>("/api/analyze", { method: "POST", body: form }),
  getObservations: (params: Record<string, string | number | boolean | undefined> = {}) => {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    }
    return reqJson<{ total: number; items: ObservationSummary[] }>(`/api/observations?${qs.toString()}`);
  },
  getObservation: (obsId: string) =>
    reqJson<DetectionResponse>(`/api/observations/${encodeURIComponent(obsId)}`),
  getDossier: (obsId: string, refresh = false) =>
    reqJson<{ dossier_text: string; dossier_source: string; fallback_used: boolean }>(
      `/api/observations/${encodeURIComponent(obsId)}/dossier?refresh=${refresh}`
    ),
  getClusters: () => reqJson<DiscoveryClustersResponse>("/api/discovery/clusters"),
  recluster: (runSsl = false, minClusterSize = 3) =>
    reqJson<Record<string, unknown>>("/api/discovery/recluster", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_ssl_adaptation: runSsl, min_cluster_size: minClusterSize }),
    }),
  getEcologyAnalytics: () => reqJson<EcologicalAnalyticsResponse>("/api/analytics/ecology"),
  getProvenance: () => reqJson<ProvenanceResponse>("/api/provenance"),
  getEvalResults: () => reqJson<BenchmarkHistoryResponse>("/api/eval/results"),
  runEval: () =>
    reqJson<Record<string, unknown>>("/api/eval/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ eval_scope: "PHASE1_VALIDATION", include_stress_ablation: true }),
    }),
  solveMission: (payload: { question_text: string; task_type?: string }) =>
    reqJson<Record<string, unknown>>("/api/mission/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  evaluateDropJson: (payload: Record<string, unknown>) =>
    reqJson<Record<string, unknown>>("/api/evaluate_drop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  evaluateDropFile: (form: FormData) =>
    reqJson<Record<string, unknown>>("/api/evaluate_drop", { method: "POST", body: form }),
  getMissionTasks: () => reqJson<{ total: number; items: MissionTaskSummary[] }>("/api/mission/tasks"),
  registerPrototype: (payload: Record<string, unknown>) =>
    reqJson<Record<string, unknown>>("/api/admin/register_prototype", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getGhostSummary: <T = Record<string, unknown>>() => reqJson<T>("/api/ghost/summary"),
  runGhost: <T = Record<string, unknown>>() =>
    reqJson<T>("/api/ghost/run", { method: "POST" }),
  optimizeGhost: <T = Record<string, unknown>>(payload: {
    budget: number;
    min_per_region: number;
    w_uncertainty: number;
    w_local_loss: number;
    w_bias_gap: number;
    blind_only: boolean;
  }) =>
    reqJson<T>("/api/ghost/optimize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};

