"""SQLite WAL connection manager, schema DDL, and float32 vector BLOB helpers."""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np

from canopy.config import DB_PATH

_LOCAL = threading.local()

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    description TEXT NOT NULL,
    applied_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS site_baselines (
    site_id TEXT PRIMARY KEY,
    site_name TEXT NOT NULL,
    elevation_m REAL NOT NULL,
    habitat TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    zone_type TEXT NOT NULL DEFAULT 'FOREST_BUFFER'
        CHECK (zone_type IN ('CORE_PROTECTED', 'SHOLA_GRASSLAND', 'FOREST_BUFFER', 'EDGE_CORRIDOR')),
    baseline_noise_floor_db REAL NOT NULL DEFAULT -42.0,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS species_reference (
    taxon_id TEXT PRIMARY KEY,
    scientific_name TEXT NOT NULL UNIQUE,
    common_name TEXT NOT NULL,
    taxonomic_order TEXT NOT NULL,
    taxonomic_family TEXT NOT NULL,
    taxonomic_genus TEXT NOT NULL,
    elevation_min_m REAL NOT NULL DEFAULT 0.0,
    elevation_max_m REAL NOT NULL DEFAULT 2700.0,
    habitats_json TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(habitats_json)),
    diel_pattern TEXT NOT NULL DEFAULT 'DIURNAL'
        CHECK (diel_pattern IN ('DIURNAL', 'NOCTURNAL', 'CREPUSCULAR', 'CATHEMERAL')),
    acoustic_freq_low_hz REAL,
    acoustic_freq_high_hz REAL,
    conservation_status TEXT NOT NULL DEFAULT 'LC',
    source_origin TEXT NOT NULL DEFAULT 'public_curated',
    audio_proto_vec BLOB,
    vision_proto_vec BLOB,
    vision_model_id TEXT NOT NULL DEFAULT 'imageomics/bioclip',
    ssl_audio_proto_vec BLOB,
    ssl_vision_proto_vec BLOB,
    is_held_out INTEGER NOT NULL DEFAULT 0 CHECK (is_held_out IN (0, 1)),
    is_threat_class INTEGER NOT NULL DEFAULT 0 CHECK (is_threat_class IN (0, 1)),
    prototype_version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS taxonomic_anchors (
    anchor_id TEXT PRIMARY KEY,
    rank_level TEXT NOT NULL CHECK (rank_level IN ('CLASS', 'ORDER', 'FAMILY', 'GENUS', 'ACOUSTIC_GUILD')),
    taxon_label TEXT NOT NULL,
    parent_anchor_id TEXT REFERENCES taxonomic_anchors(anchor_id) ON DELETE SET NULL,
    modality TEXT NOT NULL CHECK (modality IN ('VISION', 'AUDIO', 'MULTIMODAL')),
    anchor_vec BLOB NOT NULL,
    calibration_threshold REAL NOT NULL DEFAULT 0.24,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (rank_level, taxon_label, modality)
);

CREATE TABLE IF NOT EXISTS ingest_batches (
    batch_id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    source_split TEXT NOT NULL CHECK (source_split IN ('field', 'portal', 'stress', 'unlabelled', 'midnight_drop')),
    rows_ingested INTEGER NOT NULL DEFAULT 0,
    rows_cleaned INTEGER NOT NULL DEFAULT 0,
    missing_imputed_count INTEGER NOT NULL DEFAULT 0,
    duplicates_collapsed INTEGER NOT NULL DEFAULT 0,
    synonyms_canonicalized INTEGER NOT NULL DEFAULT 0,
    conflicts_flagged INTEGER NOT NULL DEFAULT 0,
    cleaning_log_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(cleaning_log_json)),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS observations (
    obs_id TEXT PRIMARY KEY,
    seq_id TEXT,
    site_id TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    captured_hour INTEGER NOT NULL CHECK (captured_hour BETWEEN 0 AND 23),
    elevation_m REAL NOT NULL,
    habitat TEXT NOT NULL,
    lat REAL,
    lon REAL,
    audio_path TEXT,
    image_path TEXT,
    tabular_features_json TEXT CHECK (tabular_features_json IS NULL OR json_valid(tabular_features_json)),
    raw_species_label TEXT,
    canonical_species_label TEXT,
    label_conflict_flag INTEGER NOT NULL DEFAULT 0 CHECK (label_conflict_flag IN (0, 1)),
    dedup_hash TEXT NOT NULL,
    image_dhash TEXT,
    audio_fingerprint_vec BLOB,
    is_duplicate INTEGER NOT NULL DEFAULT 0 CHECK (is_duplicate IN (0, 1)),
    duplicate_of_obs_id TEXT REFERENCES observations(obs_id) ON DELETE SET NULL,
    imputed_fields_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(imputed_fields_json)),
    source_split TEXT NOT NULL CHECK (source_split IN ('field', 'portal', 'stress', 'unlabelled', 'midnight_drop')),
    source_license TEXT NOT NULL DEFAULT 'CC-BY-4.0',
    source_url TEXT,
    ingest_batch_id TEXT REFERENCES ingest_batches(batch_id) ON DELETE SET NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS discovery_clusters (
    cluster_id TEXT PRIMARY KEY,
    cluster_label TEXT NOT NULL UNIQUE,
    modality_origin TEXT NOT NULL CHECK (modality_origin IN ('AUDIO', 'VISION', 'MULTIMODAL')),
    classification TEXT NOT NULL CHECK (classification IN ('BIOLOGICAL_CANDIDATE', 'ENV_ARTEFACT')),
    member_count INTEGER NOT NULL DEFAULT 0,
    site_spread INTEGER NOT NULL DEFAULT 0,
    dominant_taxonomic_anchor TEXT,
    dominant_anchor_score REAL,
    cross_modal_linked INTEGER NOT NULL DEFAULT 0 CHECK (cross_modal_linked IN (0, 1)),
    linked_cluster_id TEXT REFERENCES discovery_clusters(cluster_id) ON DELETE SET NULL,
    mean_priority_score REAL NOT NULL DEFAULT 0.0,
    mean_snr REAL,
    mean_aci REAL,
    mean_ndsi REAL,
    static_bg_corr REAL,
    temporal_spread_hours REAL,
    centroid_umap_x REAL,
    centroid_umap_y REAL,
    centroid_vec BLOB,
    artefact_diagnostics_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(artefact_diagnostics_json)),
    summary_text TEXT NOT NULL DEFAULT '',
    ssl_adapted INTEGER NOT NULL DEFAULT 0 CHECK (ssl_adapted IN (0, 1)),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS cross_modal_links (
    link_id TEXT PRIMARY KEY,
    audio_cluster_id TEXT NOT NULL REFERENCES discovery_clusters(cluster_id) ON DELETE CASCADE,
    vision_cluster_id TEXT NOT NULL REFERENCES discovery_clusters(cluster_id) ON DELETE CASCADE,
    shared_sites_json TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(shared_sites_json)),
    co_occurrence_count INTEGER NOT NULL DEFAULT 0,
    max_time_delta_min REAL NOT NULL DEFAULT 30.0,
    link_confidence REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (audio_cluster_id, vision_cluster_id)
);

CREATE TABLE IF NOT EXISTS detections (
    det_id TEXT PRIMARY KEY,
    obs_id TEXT NOT NULL UNIQUE REFERENCES observations(obs_id) ON DELETE CASCADE,
    modality_mode TEXT NOT NULL CHECK (modality_mode IN ('MULTIMODAL', 'AUDIO_ONLY', 'IMAGE_ONLY', 'TABULAR_ONLY')),
    gate_status TEXT NOT NULL
        CHECK (gate_status IN ('KNOWN_SPECIES', 'UNFAMILIAR_BIOLOGICAL', 'NOISE_ARTEFACT', 'AMBIGUOUS')),
    gate_substatus TEXT NOT NULL DEFAULT 'NONE'
        CHECK (gate_substatus IN (
            'NONE',
            'KNOWN_WITH_ECOLOGICAL_ANOMALY',
            'ANTHROPOGENIC_THREAT',
            'CLEAN_CO_OCCURRENCE',
            'ASYMMETRIC_DEGRADATION'
        )),
    predicted_taxon TEXT,
    predicted_taxon_id TEXT REFERENCES species_reference(taxon_id) ON DELETE SET NULL,
    taxonomic_backoff_rank TEXT,
    taxonomic_backoff_label TEXT,
    taxonomic_backoff_score REAL,
    confidence REAL NOT NULL DEFAULT 0.0,
    s_max REAL NOT NULL DEFAULT 0.0,
    s_second REAL NOT NULL DEFAULT 0.0,
    ood_distance REAL NOT NULL DEFAULT 0.0,
    eco_plausibility REAL NOT NULL DEFAULT 0.0,
    audio_reliability REAL NOT NULL DEFAULT 0.0,
    vision_reliability REAL NOT NULL DEFAULT 0.0,
    bio_purity REAL NOT NULL DEFAULT 0.0,
    conflict_flag INTEGER NOT NULL DEFAULT 0 CHECK (conflict_flag IN (0, 1)),
    conflict_reason TEXT,
    priority_score REAL NOT NULL DEFAULT 0.0,
    priority_breakdown_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(priority_breakdown_json)),
    sub_events_json TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(sub_events_json)),
    xai_evidence_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(xai_evidence_json)),
    dossier_text TEXT,
    dossier_source TEXT NOT NULL DEFAULT 'PENDING'
        CHECK (dossier_source IN ('PENDING', 'ADAPTION_RESPONSES', 'OFFLINE_DETERMINISTIC')),
    cluster_id TEXT REFERENCES discovery_clusters(cluster_id) ON DELETE SET NULL,
    umap_x REAL,
    umap_y REAL,
    projection_method TEXT DEFAULT 'UMAP' CHECK (projection_method IN ('UMAP', 'PCA_FALLBACK')),
    spectrogram_url TEXT,
    dehazed_image_url TEXT,
    annotated_image_url TEXT,
    audio_embed_vec BLOB,
    vision_embed_vec BLOB,
    ssl_fused_vec BLOB,
    model_version TEXT NOT NULL DEFAULT 'canopy-v1.0',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS sub_events (
    sub_event_id TEXT PRIMARY KEY,
    det_id TEXT NOT NULL REFERENCES detections(det_id) ON DELETE CASCADE,
    obs_id TEXT NOT NULL REFERENCES observations(obs_id) ON DELETE CASCADE,
    modality TEXT NOT NULL CHECK (modality IN ('AUDIO_BAND', 'VISION_ROI')),
    event_index INTEGER NOT NULL,
    t_start_s REAL,
    t_end_s REAL,
    f_min_hz REAL,
    f_max_hz REAL,
    band_label TEXT,
    band_snr_db REAL,
    bbox_x1 REAL,
    bbox_y1 REAL,
    bbox_x2 REAL,
    bbox_y2 REAL,
    roi_confidence REAL,
    sharpness_score REAL,
    predicted_taxon TEXT,
    taxonomic_backoff_label TEXT,
    gate_status TEXT NOT NULL CHECK (gate_status IN ('KNOWN_SPECIES', 'UNFAMILIAR_BIOLOGICAL', 'NOISE_ARTEFACT', 'AMBIGUOUS')),
    confidence REAL NOT NULL DEFAULT 0.0,
    ood_distance REAL NOT NULL DEFAULT 0.0,
    embedding_vec BLOB,
    cluster_id TEXT REFERENCES discovery_clusters(cluster_id) ON DELETE SET NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (det_id, modality, event_index)
);

CREATE TABLE IF NOT EXISTS adaption_runs (
    run_id TEXT PRIMARY KEY,
    run_type TEXT NOT NULL CHECK (run_type IN ('adaptive_data', 'augment', 'invent', 'autoscientist', 'eval', 'responses_eval', 'stack_deploy', 'midnight_quest')),
    dataset_id TEXT,
    model_id TEXT,
    base_model TEXT,
    training_method TEXT,
    purpose TEXT NOT NULL,
    row_count INTEGER NOT NULL DEFAULT 0,
    score_before REAL,
    score_after REAL,
    grade_before TEXT,
    grade_after TEXT,
    improvement_percent REAL,
    percentile_after REAL,
    target_win_rate REAL,
    achieved_win_rate REAL,
    credits_used REAL DEFAULT 0.0,
    receipt_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(receipt_json)),
    artifact_path TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS mission_tasks (
    task_id TEXT PRIMARY KEY,
    mission_code TEXT NOT NULL DEFAULT '12AM_QUEST',
    task_type TEXT NOT NULL CHECK (task_type IN (
        'QUESTION_SOLVE',
        'EVALUATE_DROP',
        'ECOLOGICAL_ADJUDICATION',
        'THREAT_TRIAGE',
        'CUSTOM_PLUGIN'
    )),
    input_mode TEXT NOT NULL CHECK (input_mode IN (
        'TEXT_QUESTION',
        'TABULAR_ROWS',
        'MEDIA_BUNDLE',
        'MIXED_DROP'
    )),
    title TEXT NOT NULL,
    prompt_or_payload_json TEXT NOT NULL CHECK (json_valid(prompt_or_payload_json)),
    status TEXT NOT NULL CHECK (status IN ('PENDING', 'RUNNING', 'COMPLETED', 'COMPLETED_OFFLINE_FALLBACK', 'FAILED')),
    answer_summary TEXT NOT NULL DEFAULT '',
    structured_result_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(structured_result_json)),
    confidence REAL NOT NULL DEFAULT 0.0,
    evidence_refs_json TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(evidence_refs_json)),
    reasoning_mode TEXT NOT NULL CHECK (reasoning_mode IN (
        'ADAPTION_ECOREASONER',
        'FROZEN_DETERMINISTIC_MATH',
        'HYBRID_GROUNDED'
    )),
    frozen_weights_verified INTEGER NOT NULL DEFAULT 1 CHECK (frozen_weights_verified IN (0, 1)),
    model_state_checksum TEXT NOT NULL DEFAULT '',
    latency_ms REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS benchmark_history (
    eval_id TEXT PRIMARY KEY,
    eval_scope TEXT NOT NULL CHECK (eval_scope IN ('PHASE1_VALIDATION', 'STRESS_ABLATION', 'MIDNIGHT_DROP')),
    model_version TEXT NOT NULL,
    ssl_enabled INTEGER NOT NULL DEFAULT 1 CHECK (ssl_enabled IN (0, 1)),
    ssl_gamma REAL NOT NULL DEFAULT 0.5,
    sample_count INTEGER NOT NULL DEFAULT 0,
    known_macro_f1 REAL,
    known_top1_acc REAL,
    ood_auroc REAL,
    ood_fpr95 REAL,
    noise_rejection_rate REAL,
    hdbscan_nmi_pre_ssl REAL,
    hdbscan_nmi_post_ssl REAL,
    silhouette_pre_ssl REAL,
    silhouette_post_ssl REAL,
    clean_multimodal_f1 REAL,
    corrupted_multimodal_f1 REAL,
    audio_only_f1 REAL,
    image_only_f1 REAL,
    metrics_detail_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(metrics_detail_json)),
    report_markdown_path TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS demo_scenarios (
    scenario_id TEXT PRIMARY KEY,
    pill_label TEXT NOT NULL,
    short_description TEXT NOT NULL,
    obs_id TEXT NOT NULL REFERENCES observations(obs_id) ON DELETE CASCADE,
    expected_gate TEXT NOT NULL,
    display_order INTEGER NOT NULL DEFAULT 0,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_obs_site_time ON observations(site_id, captured_at);
CREATE INDEX IF NOT EXISTS idx_obs_dedup_hash ON observations(dedup_hash);
CREATE INDEX IF NOT EXISTS idx_obs_dhash ON observations(image_dhash);
CREATE INDEX IF NOT EXISTS idx_obs_seq ON observations(seq_id);
CREATE INDEX IF NOT EXISTS idx_obs_split_dup ON observations(source_split, is_duplicate);
CREATE INDEX IF NOT EXISTS idx_obs_batch ON observations(ingest_batch_id);
CREATE INDEX IF NOT EXISTS idx_det_priority ON detections(priority_score DESC);
CREATE INDEX IF NOT EXISTS idx_det_gate_priority ON detections(gate_status, priority_score DESC);
CREATE INDEX IF NOT EXISTS idx_det_substatus ON detections(gate_substatus);
CREATE INDEX IF NOT EXISTS idx_det_cluster ON detections(cluster_id);
CREATE INDEX IF NOT EXISTS idx_det_conflict ON detections(conflict_flag, priority_score DESC);
CREATE INDEX IF NOT EXISTS idx_det_taxon ON detections(predicted_taxon_id);
CREATE INDEX IF NOT EXISTS idx_sub_det ON sub_events(det_id, modality, event_index);
CREATE INDEX IF NOT EXISTS idx_sub_obs ON sub_events(obs_id);
CREATE INDEX IF NOT EXISTS idx_sub_cluster ON sub_events(cluster_id);
CREATE INDEX IF NOT EXISTS idx_cluster_class ON discovery_clusters(classification, mean_priority_score DESC);
CREATE INDEX IF NOT EXISTS idx_species_heldout ON species_reference(is_held_out, taxonomic_family);
CREATE INDEX IF NOT EXISTS idx_anchors_rank ON taxonomic_anchors(rank_level, modality);
CREATE INDEX IF NOT EXISTS idx_adaption_type_time ON adaption_runs(run_type, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_mission_time ON mission_tasks(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_mission_type_status ON mission_tasks(task_type, status);
CREATE INDEX IF NOT EXISTS idx_bench_scope_time ON benchmark_history(eval_scope, created_at DESC);
"""


def _configure_conn(conn: sqlite3.Connection) -> None:
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("PRAGMA cache_size = -32000;")


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Return a thread-local WAL-enabled SQLite connection."""
    target = Path(db_path or DB_PATH)
    cache: dict[str, sqlite3.Connection] = getattr(_LOCAL, "conns", None)
    if cache is None:
        cache = {}
        _LOCAL.conns = cache
    key = str(target.resolve())
    conn = cache.get(key)
    if conn is None:
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target), check_same_thread=False, timeout=15.0)
        _configure_conn(conn)
        cache[key] = conn
    return conn


def close_thread_connections() -> None:
    """Close cached thread-local SQLite connections (useful in tests)."""
    cache: dict[str, sqlite3.Connection] | None = getattr(_LOCAL, "conns", None)
    if cache:
        for conn in cache.values():
            try:
                conn.close()
            except Exception:
                pass
        cache.clear()


@contextmanager
def transaction(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Immediate write transaction with retry backoff on SQLite lock contention."""
    conn = get_connection(db_path)
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                yield conn
                conn.commit()
                return
            except Exception:
                conn.rollback()
                raise
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() and attempt < 3:
                last_err = exc
                time.sleep(0.05 * (2**attempt))
                continue
            raise
    if last_err:
        raise last_err


def init_db(db_path: Path | None = None) -> None:
    """Create all 14 tables and indexes idempotently."""
    with transaction(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, description) VALUES (1, 'Initial CANOPY-OS v1 schema');"
        )


def pack_vector(vec: np.ndarray | None) -> bytes | None:
    """L2-normalize and serialize float32 array to little-endian raw bytes."""
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr.astype("<f4", copy=False).tobytes()


def unpack_vector(blob: bytes | None) -> np.ndarray | None:
    """Deserialize little-endian float32 BLOB back to 1D numpy vector."""
    if blob is None:
        return None
    return np.frombuffer(blob, dtype="<f4").copy()

