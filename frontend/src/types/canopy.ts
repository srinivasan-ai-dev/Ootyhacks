export type GateStatus =
  | "KNOWN_SPECIES"
  | "UNFAMILIAR_BIOLOGICAL"
  | "NOISE_ARTEFACT"
  | "AMBIGUOUS";

export type GateSubstatus =
  | "NONE"
  | "KNOWN_WITH_ECOLOGICAL_ANOMALY"
  | "ANTHROPOGENIC_THREAT"
  | "CLEAN_CO_OCCURRENCE"
  | "ASYMMETRIC_DEGRADATION";

export type ModalityMode = "MULTIMODAL" | "AUDIO_ONLY" | "IMAGE_ONLY" | "TABULAR_ONLY";

export interface HealthResponse {
  status: "OK" | "DEGRADED";
  offline_mode: boolean;
  frozen_eval_mode: boolean;
  models: {
    bioclip: boolean;
    yamnet_onnx: boolean;
    birdnet_onnx: boolean;
    roi_detector: boolean;
    ssl_adapter: boolean;
    sqlite_db: boolean;
  };
  active_species_prototypes: number;
  active_taxonomic_anchors: number;
  observation_count: number;
  cache_size_mb: number;
  uptime_s: number;
  weights_warning?: string | null;
}

export interface DemoScenarioMeta {
  scenario_id: string;
  pill_label: string;
  short_description: string;
  obs_id: string;
  expected_gate: GateStatus;
  expected_match?: string | null;
  display_order: number;
}

export interface SubEvent {
  sub_event_id: string;
  modality: "AUDIO_BAND" | "VISION_ROI";
  event_index: number;
  t_start_s?: number | null;
  t_end_s?: number | null;
  f_min_hz?: number | null;
  f_max_hz?: number | null;
  band_label?: string | null;
  band_snr_db?: number | null;
  bbox_norm?: [number, number, number, number] | null;
  roi_confidence?: number | null;
  sharpness_score?: number | null;
  predicted_taxon?: string | null;
  gate_status: GateStatus;
  confidence: number;
  ood_distance: number;
}

export interface PriorityBreakdown {
  n_novel: number;
  r_cluster: number;
  q_purity: number;
  e_surprise: number;
  c_endemic_conflict: number;
  formula_weights: Record<string, number>;
}

export interface DetectionResponse {
  det_id: string;
  obs_id: string;
  seq_id?: string | null;
  site_id: string;
  captured_at: string;
  elevation_m: number;
  habitat: string;
  source_split: string;
  imputed_fields: Record<string, unknown>;
  modality_mode: ModalityMode;
  gate_status: GateStatus;
  gate_substatus: GateSubstatus;
  predicted_taxon?: string | null;
  predicted_common_name?: string | null;
  taxonomic_backoff_rank?: string | null;
  taxonomic_backoff_label?: string | null;
  taxonomic_backoff_score?: number | null;
  confidence: number;
  s_max: number;
  s_second: number;
  ood_distance: number;
  eco_plausibility: number;
  audio_reliability: number;
  vision_reliability: number;
  bio_purity: number;
  conflict_flag: boolean;
  conflict_reason?: string | null;
  priority_score: number;
  priority_breakdown: PriorityBreakdown;
  sub_events: SubEvent[];
  xai_evidence: {
    audio_sim_top1?: number | null;
    vision_sim_top1?: number | null;
    fused_s_max: number;
    fused_s_second: number;
    margin: number;
    ood_distance: number;
    ood_threshold_d95: number;
    conformal_set_size: number;
    conformal_qhat: number;
    modal_divergence: number;
    metadata_skipped?: boolean;
    metadata_note?: string | null;
    ecological_breakdown: Record<string, number>;
    top_candidates: Array<Record<string, unknown>>;
    taxonomic_backoff_chain: Array<{
      rank: string;
      label: string;
      score: number;
      threshold: number;
      passed: boolean;
    }>;
    audio_diagnostics: Record<string, unknown>;
    vision_diagnostics: Record<string, unknown>;
    decision_rationale: string[];
  };
  dossier_text?: string | null;
  dossier_source: string;
  cluster_id?: string | null;
  audio_url?: string | null;
  image_url?: string | null;
  dehazed_image_url?: string | null;
  annotated_image_url?: string | null;
  spectrogram_url?: string | null;
  pcen_spectrogram_url?: string | null;
  created_at: string;
}

export interface ObservationSummary {
  obs_id: string;
  det_id: string;
  site_id: string;
  captured_at: string;
  elevation_m: number;
  habitat: string;
  modality_mode: ModalityMode;
  gate_status: GateStatus;
  gate_substatus: GateSubstatus;
  predicted_taxon?: string | null;
  taxonomic_backoff_label?: string | null;
  confidence: number;
  eco_plausibility: number;
  conflict_flag: boolean;
  priority_score: number;
  priority_breakdown: PriorityBreakdown;
  cluster_id?: string | null;
  umap_x?: number | null;
  umap_y?: number | null;
  audio_url?: string | null;
  image_url?: string | null;
  source_split: string;
}

export interface DiscoveryClustersResponse {
  projection_method: "UMAP" | "PCA_FALLBACK";
  clusters: Array<{
    cluster_id: string;
    cluster_label: string;
    modality_origin: string;
    classification: "BIOLOGICAL_CANDIDATE" | "ENV_ARTEFACT";
    member_count: number;
    site_spread: number;
    dominant_taxonomic_anchor?: string | null;
    dominant_anchor_score?: number | null;
    cross_modal_linked: boolean;
    linked_cluster_id?: string | null;
    mean_priority_score: number;
    mean_snr?: number | null;
    mean_aci?: number | null;
    mean_ndsi?: number | null;
    centroid_umap_x?: number;
    centroid_umap_y?: number;
    summary_text: string;
    sample_obs_ids: string[];
    artefact_diagnostics: Record<string, unknown>;
  }>;
  points: Array<{
    obs_id: string;
    det_id: string;
    umap_x: number;
    umap_y: number;
    cluster_id?: string | null;
    cluster_label?: string | null;
    gate_status: GateStatus;
    modality_mode: ModalityMode;
    site_id: string;
    taxonomic_backoff_label?: string | null;
    predicted_taxon?: string | null;
    priority_score: number;
  }>;
  cross_modal_links: Array<{
    link_id: string;
    audio_cluster_id: string;
    vision_cluster_id: string;
    shared_sites: string[];
    co_occurrence_count: number;
    link_confidence: number;
  }>;
}

export interface EcologicalAnalyticsResponse {
  total_observations: number;
  gate_counts: Record<string, number>;
  elevation_bands: Array<{
    band_label: string;
    known_count: number;
    unfamiliar_count: number;
    ambiguous_count: number;
    noise_count: number;
    anomaly_count: number;
    species_richness: number;
  }>;
  diel_heatmap: Array<{
    taxon_or_guild: string;
    hour: number;
    count: number;
  }>;
  site_metrics: Array<{
    site_id: string;
    site_name: string;
    elevation_m: number;
    habitat: string;
    total_obs: number;
    known_richness: number;
    unfamiliar_count: number;
    mean_ndsi?: number | null;
    threat_alerts: number;
  }>;
  anomalies: ObservationSummary[];
}

export interface ProvenanceResponse {
  dataset_sources: Array<Record<string, unknown>>;
  cleaning_totals: {
    ing: number;
    imp: number;
    dup: number;
    syn: number;
    conf: number;
  };
  adaption_runs: Array<{
    run_id: string;
    run_type: string;
    dataset_id?: string | null;
    model_id?: string | null;
    base_model?: string | null;
    purpose: string;
    row_count: number;
    score_before?: number | null;
    score_after?: number | null;
    grade_before?: string | null;
    grade_after?: string | null;
    improvement_percent?: number | null;
    percentile_after?: number | null;
    target_win_rate?: number | null;
    achieved_win_rate?: number | null;
    created_at: string;
  }>;
  benchmark_summary_path: string;
}

export interface BenchmarkHistoryResponse {
  latest: {
    eval_id: string;
    eval_scope: string;
    model_version: string;
    ssl_enabled?: boolean | number | null;
    sample_count: number;
    known_macro_f1?: number | null;
    known_top1_acc?: number | null;
    ood_auroc?: number | null;
    ood_fpr95?: number | null;
    noise_rejection_rate?: number | null;
    hdbscan_nmi_pre_ssl?: number | null;
    hdbscan_nmi_post_ssl?: number | null;
    silhouette_pre_ssl?: number | null;
    silhouette_post_ssl?: number | null;
    clean_multimodal_f1?: number | null;
    corrupted_multimodal_f1?: number | null;
    audio_only_f1?: number | null;
    image_only_f1?: number | null;
    report_markdown_path?: string | null;
    raw_unmatched_detector_rows?: number | null;
    raw_unmatched_detector_keys?: number | null;
    metrics_detail: Record<string, unknown>;
    created_at: string;
  } | null;
  history: unknown[];
}

export interface MissionTaskSummary {
  task_id: string;
  mission_code: string;
  task_type: string;
  input_mode: string;
  title: string;
  status: string;
  answer_summary: string;
  confidence: number;
  reasoning_mode: string;
  frozen_weights_verified: boolean;
  latency_ms: number;
  created_at: string;
}

