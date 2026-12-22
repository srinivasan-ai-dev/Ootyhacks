"""Core REST API routes for CANOPY-OS."""

from __future__ import annotations

import json
import math
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool

from canopy.adaption_pipe.dossier import generate_grounded_dossier
from canopy.api.schemas import EvalRunRequest, HealthResponse, ModelReadiness, ReclusterRequest, RegisterPrototypeRequest
from canopy.audio.embedder import ACOUSTIC_EMBEDDER
from canopy.config import CACHE_DIR, CONFIG, DATA_DIR, DOCS_DIR, MODELS_CACHE_DIR, ROOT_DIR
from canopy.db import get_connection, pack_vector, transaction
from canopy.eval.benchmark import run_benchmark
from canopy.ingest.cleaner import clean_and_integrate_records
from canopy.ingest.schema_adapter import load_tabular_file, normalize_records
from canopy.pipeline import analyze_observation, recluster_observations
from canopy.vision.detector import ROI_DETECTOR
from canopy.vision.embedder import VISION_EMBEDDER

router = APIRouter(prefix="/api", tags=["canopy-core"])
_START_TIME = time.time()
_SAFE_MEDIA_PREFIXES = (
    "raw",
    "stress_test",
    "cache/spectrograms",
    "cache/annotated",
    "cache/dehazed",
    "cache/uploads",
    "cache/renders",
)


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 2)


@router.get("/health", response_model=HealthResponse)
def api_health() -> HealthResponse:
    conn = get_connection()
    sp_cnt = conn.execute("SELECT COUNT(*) FROM species_reference WHERE is_held_out = 0").fetchone()[0]
    anc_cnt = conn.execute("SELECT COUNT(*) FROM taxonomic_anchors").fetchone()[0]
    obs_cnt = conn.execute("SELECT COUNT(*) FROM observations WHERE is_duplicate = 0").fetchone()[0]

    readiness = ModelReadiness(
        bioclip=VISION_EMBEDDER.is_ready(),
        yamnet_onnx=ACOUSTIC_EMBEDDER.is_ready(),
        birdnet_onnx=(MODELS_CACHE_DIR / "birdnet_v24.onnx").exists(),
        roi_detector=True,
        ssl_adapter=True,
        sqlite_db=True,
    )
    return HealthResponse(
        status="OK",
        offline_mode=CONFIG.offline_mode,
        frozen_eval_mode=CONFIG.eval_frozen_mode,
        models=readiness,
        active_species_prototypes=int(sp_cnt),
        active_taxonomic_anchors=int(anc_cnt),
        observation_count=int(obs_cnt),
        cache_size_mb=_dir_size_mb(MODELS_CACHE_DIR) + _dir_size_mb(CACHE_DIR),
        uptime_s=round(time.time() - _START_TIME, 1),
    )


@router.get("/config")
def api_config() -> dict[str, Any]:
    return CONFIG.to_dict()


@router.get("/demo/scenarios")
def api_list_demo_scenarios() -> list[dict[str, Any]]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT scenario_id, pill_label, short_description, obs_id, expected_gate, display_order FROM demo_scenarios WHERE is_active = 1 ORDER BY display_order"
    ).fetchall()
    return [dict(r) for r in rows]


@router.post("/demo/run/{scenario_id}")
def api_run_demo_scenario(scenario_id: str) -> dict[str, Any]:
    conn = get_connection()
    row = conn.execute("SELECT obs_id FROM demo_scenarios WHERE scenario_id = ?", (scenario_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Demo scenario not found: {scenario_id}")
    return api_get_observation(str(row["obs_id"]))


@router.post("/analyze")
async def api_analyze(
    audio: UploadFile | None = File(default=None),
    image: UploadFile | None = File(default=None),
    metadata_json: str = Form(default="{}"),
    tabular_features_json: str = Form(default="{}"),
) -> dict[str, Any]:
    if audio is None and image is None and (not tabular_features_json or tabular_features_json.strip() in {"", "{}"}):
        raise HTTPException(status_code=400, detail="Provide at least one modality: audio, image, or tabular features.")

    try:
        meta = json.loads(metadata_json or "{}")
        tab = json.loads(tabular_features_json or "{}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON in metadata or tabular features: {exc}") from exc
    if not isinstance(meta, dict) or not isinstance(tab, dict):
        raise HTTPException(status_code=400, detail="metadata_json and tabular_features_json must be JSON objects.")
    upload_dir = CACHE_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    obs_id = f"OBS-{uuid.uuid4().hex[:10].upper()}"

    audio_path = None
    if audio is not None and audio.filename:
        raw_a = await audio.read()
        if not raw_a:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        ext_a = Path(audio.filename).suffix or ".wav"
        a_dest = upload_dir / f"{obs_id}{ext_a}"
        a_dest.write_bytes(raw_a)
        audio_path = str(a_dest.resolve())

    image_path = None
    if image is not None and image.filename:
        raw_v = await image.read()
        if not raw_v:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
        ext_v = Path(image.filename).suffix or ".jpg"
        v_dest = upload_dir / f"{obs_id}{ext_v}"
        v_dest.write_bytes(raw_v)
        image_path = str(v_dest.resolve())

    raw_rec = {
        "obs_id": obs_id,
        "site_id": meta.get("site_id"),
        "captured_at": meta.get("captured_at"),
        "elevation_m": meta.get("elevation_m"),
        "habitat": meta.get("habitat"),
        "lat": meta.get("lat"),
        "lon": meta.get("lon"),
        "audio_path": audio_path,
        "image_path": image_path,
        "source_split": meta.get("source_split", "field"),
        "tabular_features": tab,
    }
    try:
        cleaned, _ = clean_and_integrate_records([raw_rec])
        return await run_in_threadpool(lambda: analyze_observation(cleaned[0], persist=True, generate_visuals=True))
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid observation input: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Media analysis failed: {exc}") from exc


@router.post("/ingest/batch")
async def api_ingest_batch(
    file: UploadFile = File(...),
    source_name: str = Form(default="batch_upload"),
    source_split: str = Form(default="unlabelled"),
    column_mapping_json: str = Form(default="{}"),
    auto_recluster: bool = Form(default=True),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded batch file is empty.")
    tmp_dir = CACHE_DIR / "batches"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = tmp_dir / f"{uuid.uuid4().hex[:8]}_{Path(file.filename or 'batch.csv').name}"
    tmp_file.write_bytes(raw_bytes)

    try:
        col_map = json.loads(column_mapping_json or "{}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid column_mapping_json: {exc}") from exc
    if not isinstance(col_map, dict):
        raise HTTPException(status_code=400, detail="column_mapping_json must be a JSON object.")

    try:
        df = load_tabular_file(tmp_file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported or invalid batch file: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to parse batch file: {exc}") from exc

    try:
        norm = normalize_records(df.to_dict(orient="records"), source_split=source_split, base_dir=DATA_DIR, custom_mapping=col_map)
        cleaned, stats = clean_and_integrate_records(norm)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=f"Batch normalization/cleaning failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Batch cleaning failed: {exc}") from exc

    batch_id = f"BATCH-{uuid.uuid4().hex[:8].upper()}"
    with transaction() as conn:
        conn.execute(
            """
            INSERT INTO ingest_batches (
                batch_id, source_name, source_split, rows_ingested, rows_cleaned,
                missing_imputed_count, duplicates_collapsed, synonyms_canonicalized, conflicts_flagged, cleaning_log_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                batch_id,
                source_name,
                source_split,
                stats["rows_ingested"],
                stats["rows_cleaned"],
                stats["missing_imputed_count"],
                stats["duplicates_collapsed"],
                stats["synonyms_canonicalized"],
                stats["conflicts_flagged"],
                json.dumps(stats),
            ),
        )

    processed_ids: list[str] = []
    errors: list[dict[str, str]] = []
    for item in cleaned:
        item["ingest_batch_id"] = batch_id
        if item.get("is_duplicate"):
            continue
        try:
            res = await run_in_threadpool(lambda r=item: analyze_observation(r, persist=True, generate_visuals=True))
            processed_ids.append(res["obs_id"])
        except Exception as exc:
            errors.append({"obs_id": str(item.get("obs_id") or ""), "error": str(exc)})

    if auto_recluster and processed_ids:
        await run_in_threadpool(lambda: recluster_observations(run_ssl_adaptation=False))

    return {
        "batch_id": batch_id,
        **stats,
        "processed_obs_ids": processed_ids,
        "errors": errors,
        "reclustered": auto_recluster,
        "cleaning_log": stats,
    }


@router.get("/observations")
def api_list_observations(
    gate_status: str | None = None,
    site_id: str | None = None,
    source_split: str | None = None,
    min_priority: float = 0.0,
    conflict_only: bool = False,
    cluster_id: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    conn = get_connection()
    where = ["o.is_duplicate = 0", "d.priority_score >= ?"]
    params: list[Any] = [min_priority]
    if gate_status:
        where.append("d.gate_status = ?")
        params.append(gate_status)
    if site_id:
        where.append("o.site_id = ?")
        params.append(site_id)
    if source_split:
        where.append("o.source_split = ?")
        params.append(source_split)
    if conflict_only:
        where.append("d.conflict_flag = 1")
    if cluster_id:
        where.append("d.cluster_id = ?")
        params.append(cluster_id)

    where_sql = " AND ".join(where)
    total = conn.execute(
        f"SELECT COUNT(*) FROM detections d JOIN observations o ON d.obs_id = o.obs_id WHERE {where_sql}",
        tuple(params),
    ).fetchone()[0]

    rows = conn.execute(
        f"""
        SELECT o.obs_id, d.det_id, o.site_id, o.captured_at, o.elevation_m, o.habitat,
               o.audio_path, o.image_path, o.source_split,
               d.modality_mode, d.gate_status, d.gate_substatus, d.predicted_taxon,
               d.taxonomic_backoff_label, d.confidence, d.eco_plausibility,
               d.conflict_flag, d.priority_score, d.priority_breakdown_json, d.cluster_id
        FROM detections d
        JOIN observations o ON d.obs_id = o.obs_id
        WHERE {where_sql}
        ORDER BY d.priority_score DESC
        LIMIT ? OFFSET ?
        """,
        tuple([*params, limit, offset]),
    ).fetchall()

    items = []
    for r in rows:
        d = dict(r)
        d["conflict_flag"] = bool(d["conflict_flag"])
        d["priority_breakdown"] = json.loads(d.pop("priority_breakdown_json") or "{}")
        d["audio_url"] = _rel_media(d.pop("audio_path"))
        d["image_url"] = _rel_media(d.pop("image_path"))
        items.append(d)
    return {"total": int(total), "limit": limit, "offset": offset, "items": items}


def _rel_media(fpath: str | None) -> str | None:
    if not fpath:
        return None
    try:
        rel = Path(fpath).resolve().relative_to(DATA_DIR.resolve()).as_posix()
    except Exception:
        return None
    if any(rel == prefix or rel.startswith(f"{prefix}/") for prefix in _SAFE_MEDIA_PREFIXES):
        return f"/media/{rel}"
    return None


@router.get("/observations/{obs_id}")
def api_get_observation(obs_id: str) -> dict[str, Any]:
    conn = get_connection()
    row = conn.execute(
        """
        SELECT d.*, o.seq_id, o.site_id, o.captured_at, o.elevation_m, o.habitat,
               o.audio_path, o.image_path, o.imputed_fields_json, o.source_split,
               s.common_name AS predicted_common_name
        FROM detections d
        JOIN observations o ON d.obs_id = o.obs_id
        LEFT JOIN species_reference s
          ON d.predicted_taxon_id = s.taxon_id
          OR (d.predicted_taxon_id IS NULL AND d.predicted_taxon IS NOT NULL AND s.scientific_name = d.predicted_taxon)
        WHERE o.obs_id = ?
        """,
        (obs_id,),
    ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Observation not found: {obs_id}")

    r = dict(row)
    xai = json.loads(r.pop("xai_evidence_json") or "{}")
    ad = xai.get("audio_diagnostics") or {}
    return {
        "det_id": r["det_id"],
        "obs_id": r["obs_id"],
        "seq_id": r["seq_id"],
        "site_id": r["site_id"],
        "captured_at": r["captured_at"],
        "elevation_m": r["elevation_m"],
        "habitat": r["habitat"],
        "source_split": r["source_split"],
        "imputed_fields": json.loads(r.pop("imputed_fields_json") or "{}"),
        "modality_mode": r["modality_mode"],
        "gate_status": r["gate_status"],
        "gate_substatus": r["gate_substatus"],
        "predicted_taxon": r["predicted_taxon"],
        "predicted_common_name": r["predicted_common_name"] or r["predicted_taxon"],
        "taxonomic_backoff_rank": r["taxonomic_backoff_rank"],
        "taxonomic_backoff_label": r["taxonomic_backoff_label"],
        "taxonomic_backoff_score": r["taxonomic_backoff_score"],
        "confidence": r["confidence"],
        "s_max": r["s_max"],
        "s_second": r["s_second"],
        "ood_distance": r["ood_distance"],
        "eco_plausibility": r["eco_plausibility"],
        "audio_reliability": r["audio_reliability"],
        "vision_reliability": r["vision_reliability"],
        "bio_purity": r["bio_purity"],
        "conflict_flag": bool(r["conflict_flag"]),
        "conflict_reason": r["conflict_reason"],
        "priority_score": r["priority_score"],
        "priority_breakdown": json.loads(r.pop("priority_breakdown_json") or "{}"),
        "sub_events": json.loads(r.pop("sub_events_json") or "[]"),
        "xai_evidence": xai,
        "dossier_text": r["dossier_text"],
        "dossier_source": r["dossier_source"],
        "cluster_id": r["cluster_id"],
        "umap_x": r["umap_x"],
        "umap_y": r["umap_y"],
        "audio_url": _rel_media(r.get("audio_path")),
        "image_url": _rel_media(r.get("image_path")),
        "dehazed_image_url": r["dehazed_image_url"],
        "annotated_image_url": r["annotated_image_url"],
        "spectrogram_url": r["spectrogram_url"],
        "pcen_spectrogram_url": ad.get("pcen_spectrogram_url"),
        "created_at": r["created_at"],
    }


@router.get("/observations/{obs_id}/dossier")
def api_get_dossier(obs_id: str, refresh: bool = False) -> dict[str, Any]:
    det = api_get_observation(obs_id)
    if not refresh and det.get("dossier_text") and det.get("dossier_source") != "PENDING":
        return {
            "obs_id": obs_id,
            "dossier_text": det["dossier_text"],
            "dossier_source": det["dossier_source"],
            "fallback_used": det["dossier_source"] == "OFFLINE_DETERMINISTIC",
            "grounded_evidence_keys": ["gate_status", "priority_score", "eco_plausibility"],
            "generated_at": det["created_at"],
        }
    dos = generate_grounded_dossier(det)
    with transaction() as conn:
        conn.execute(
            "UPDATE detections SET dossier_text = ?, dossier_source = ? WHERE obs_id = ?",
            (dos["dossier_text"], dos["dossier_source"], obs_id),
        )
    return {"obs_id": obs_id, **dos}


@router.post("/discovery/recluster")
async def api_recluster(req: ReclusterRequest) -> dict[str, Any]:
    gates = tuple(g.value for g in req.include_gates)
    return await run_in_threadpool(
        lambda: recluster_observations(
            include_gates=gates,
            run_ssl_adaptation=req.run_ssl_adaptation,
            min_cluster_size=req.min_cluster_size,
            time_link_window_min=req.time_link_window_min,
        )
    )


@router.get("/discovery/clusters")
def api_get_clusters(classification: str | None = None) -> dict[str, Any]:
    conn = get_connection()
    c_sql = "SELECT * FROM discovery_clusters"
    c_params: list[Any] = []
    if classification:
        c_sql += " WHERE classification = ?"
        c_params.append(classification)
    c_sql += " ORDER BY mean_priority_score DESC"
    c_rows = conn.execute(c_sql, tuple(c_params)).fetchall()

    clusters = []
    for r in c_rows:
        d = dict(r)
        d.pop("centroid_vec", None)
        d["cross_modal_linked"] = bool(d["cross_modal_linked"])
        d["artefact_diagnostics"] = json.loads(d.pop("artefact_diagnostics_json") or "{}")
        m_rows = conn.execute(
            "SELECT obs_id FROM detections WHERE cluster_id = ? LIMIT 8",
            (d["cluster_id"],),
        ).fetchall()
        d["sample_obs_ids"] = [m["obs_id"] for m in m_rows]
        clusters.append(d)

    pts_rows = conn.execute(
        """
        SELECT d.obs_id, d.det_id, d.umap_x, d.umap_y, d.cluster_id, c.cluster_label,
               d.gate_status, d.modality_mode, o.site_id, d.taxonomic_backoff_label,
               d.predicted_taxon, d.priority_score, d.projection_method, o.audio_path, o.image_path
        FROM detections d
        JOIN observations o ON d.obs_id = o.obs_id
        LEFT JOIN discovery_clusters c ON d.cluster_id = c.cluster_id
        WHERE d.umap_x IS NOT NULL AND d.umap_y IS NOT NULL AND o.is_duplicate = 0
        """
    ).fetchall()

    points = []
    proj_method = "PCA_FALLBACK"
    for p in pts_rows:
        pd = dict(p)
        proj_method = pd.pop("projection_method") or proj_method
        pd["audio_url"] = _rel_media(pd.pop("audio_path"))
        pd["image_url"] = _rel_media(pd.pop("image_path"))
        points.append(pd)

    links_rows = conn.execute("SELECT * FROM cross_modal_links").fetchall()
    links = []
    for l in links_rows:
        ld = dict(l)
        ld["shared_sites"] = json.loads(ld.pop("shared_sites_json") or "[]")
        links.append(ld)

    return {"projection_method": proj_method, "clusters": clusters, "points": points, "cross_modal_links": links}


@router.get("/analytics/ecology")
def api_analytics_ecology(site_id: str | None = None) -> dict[str, Any]:
    conn = get_connection()
    where = "o.is_duplicate = 0"
    params: list[Any] = []
    if site_id:
        where += " AND o.site_id = ?"
        params.append(site_id)

    rows = conn.execute(
        f"""
        SELECT o.obs_id, d.det_id, o.site_id, o.captured_at, o.captured_hour, o.elevation_m, o.habitat,
               o.source_split, o.audio_path, o.image_path,
               d.modality_mode, d.gate_status, d.gate_substatus, d.predicted_taxon,
               d.taxonomic_backoff_label, d.confidence, d.eco_plausibility, d.conflict_flag,
               d.priority_score, d.priority_breakdown_json, d.cluster_id, d.xai_evidence_json
        FROM detections d JOIN observations o ON d.obs_id = o.obs_id
        WHERE {where}
        """,
        tuple(params),
    ).fetchall()

    gate_counts: dict[str, int] = {"KNOWN_SPECIES": 0, "UNFAMILIAR_BIOLOGICAL": 0, "AMBIGUOUS": 0, "NOISE_ARTEFACT": 0}
    bands_def = [("<800m", 0, 800), ("800-1400m", 800, 1400), ("1400-2000m", 1400, 2000), (">2000m", 2000, 9999)]
    band_stats: dict[str, dict[str, Any]] = {
        lbl: {"band_label": lbl, "known_count": 0, "unfamiliar_count": 0, "ambiguous_count": 0, "noise_count": 0, "anomaly_count": 0, "taxa": set()}
        for lbl, _, _ in bands_def
    }
    diel_counts: dict[tuple[str, int], int] = {}
    anomalies: list[dict[str, Any]] = []

    for r in rows:
        d = dict(r)
        g = d["gate_status"]
        gate_counts[g] = gate_counts.get(g, 0) + 1
        try:
            elev = float(d["elevation_m"])
        except (TypeError, ValueError):
            elev = None
        if elev is not None and math.isfinite(elev) and elev >= 0:
            b_lbl = next((lbl for lbl, lo, hi in bands_def if lo <= elev < hi), ">2000m")
            bs = band_stats[b_lbl]
            if g == "KNOWN_SPECIES":
                bs["known_count"] += 1
                if d["predicted_taxon"]:
                    bs["taxa"].add(d["predicted_taxon"])
            elif g == "UNFAMILIAR_BIOLOGICAL":
                bs["unfamiliar_count"] += 1
            elif g == "AMBIGUOUS":
                bs["ambiguous_count"] += 1
            else:
                bs["noise_count"] += 1
        else:
            bs = None

        if d["gate_substatus"] in ("KNOWN_WITH_ECOLOGICAL_ANOMALY", "ANTHROPOGENIC_THREAT") or g == "UNFAMILIAR_BIOLOGICAL":
            if d["gate_substatus"] == "KNOWN_WITH_ECOLOGICAL_ANOMALY" and bs is not None:
                bs["anomaly_count"] += 1
            anomalies.append(
                {
                    "obs_id": d["obs_id"],
                    "det_id": d["det_id"],
                    "site_id": d["site_id"],
                    "captured_at": d["captured_at"],
                    "elevation_m": d["elevation_m"],
                    "habitat": d["habitat"],
                    "modality_mode": d["modality_mode"],
                    "gate_status": g,
                    "gate_substatus": d["gate_substatus"],
                    "predicted_taxon": d["predicted_taxon"],
                    "taxonomic_backoff_label": d["taxonomic_backoff_label"],
                    "confidence": d["confidence"],
                    "eco_plausibility": d["eco_plausibility"],
                    "conflict_flag": bool(d["conflict_flag"]),
                    "priority_score": d["priority_score"],
                    "priority_breakdown": json.loads(d["priority_breakdown_json"] or "{}"),
                    "cluster_id": d["cluster_id"],
                    "audio_url": _rel_media(d["audio_path"]),
                    "image_url": _rel_media(d["image_path"]),
                    "source_split": d["source_split"],
                }
            )

        if g != "NOISE_ARTEFACT":
            guild = d["predicted_taxon"] or d["taxonomic_backoff_label"] or "Unfamiliar Signal"
            key = (guild, int(d["captured_hour"]))
            diel_counts[key] = diel_counts.get(key, 0) + 1

    if site_id:
        sites = conn.execute("SELECT * FROM site_baselines WHERE site_id = ?", (site_id,)).fetchall()
    else:
        sites = conn.execute("SELECT * FROM site_baselines").fetchall()
    site_metrics = []
    for s in sites:
        sid = s["site_id"]
        s_rows = [dict(r) for r in rows if r["site_id"] == sid]
        ndsis = []
        threats = 0
        taxa_set = set()
        unfam = 0
        for sr in s_rows:
            if sr["gate_status"] == "KNOWN_SPECIES" and sr["predicted_taxon"]:
                taxa_set.add(sr["predicted_taxon"])
            elif sr["gate_status"] == "UNFAMILIAR_BIOLOGICAL":
                unfam += 1
            if sr["gate_substatus"] == "ANTHROPOGENIC_THREAT":
                threats += 1
            xai = json.loads(sr["xai_evidence_json"] or "{}")
            nd = (xai.get("audio_diagnostics") or {}).get("ndsi")
            if nd is not None:
                ndsis.append(float(nd))
        site_metrics.append(
            {
                "site_id": sid,
                "site_name": s["site_name"],
                "elevation_m": s["elevation_m"],
                "habitat": s["habitat"],
                "total_obs": len(s_rows),
                "known_richness": len(taxa_set),
                "unfamiliar_count": unfam,
                "mean_ndsi": round(sum(ndsis) / len(ndsis), 3) if ndsis else None,
                "threat_alerts": threats,
            }
        )

    return {
        "total_observations": len(rows),
        "gate_counts": gate_counts,
        "elevation_bands": [
            {
                "band_label": b["band_label"],
                "known_count": b["known_count"],
                "unfamiliar_count": b["unfamiliar_count"],
                "ambiguous_count": b["ambiguous_count"],
                "noise_count": b["noise_count"],
                "anomaly_count": b["anomaly_count"],
                "species_richness": len(b["taxa"]),
            }
            for b in band_stats.values()
        ],
        "diel_heatmap": [
            {"taxon_or_guild": k[0], "hour": k[1], "count": v, "expected_match": True}
            for k, v in sorted(diel_counts.items())
        ],
        "site_metrics": site_metrics,
        "anomalies": sorted(anomalies, key=lambda x: x["priority_score"], reverse=True)[:15],
    }


@router.get("/provenance")
def api_provenance() -> dict[str, Any]:
    conn = get_connection()
    batches = conn.execute(
        "SELECT COALESCE(SUM(rows_ingested),0) AS ing, COALESCE(SUM(missing_imputed_count),0) AS imp, COALESCE(SUM(duplicates_collapsed),0) AS dup, COALESCE(SUM(synonyms_canonicalized),0) AS syn, COALESCE(SUM(conflicts_flagged),0) AS conf FROM ingest_batches"
    ).fetchone()
    runs = conn.execute("SELECT * FROM adaption_runs ORDER BY created_at DESC").fetchall()
    run_list = []
    for r in runs:
        d = dict(r)
        d.pop("receipt_json", None)
        run_list.append(d)

    split_rows = conn.execute(
        "SELECT source_split, COUNT(*) as cnt FROM observations WHERE is_duplicate = 0 GROUP BY source_split"
    ).fetchall()
    return {
        "dataset_sources": [
            {"name": "iNaturalist Research-Grade API v1 (Western Ghats / Nilgiris)", "license": "CC-BY / CC0 / CC-BY-NC", "type": "real_field_media"},
            {"name": "Adaption Adaptive Data Grounded Ecology", "license": "Project Telemetry", "type": "adapted_reference"},
            {"name": "Controlled Stress Test Fixtures", "license": "MIT", "type": "synthetic_stress"},
            {"split_breakdown": [dict(s) for s in split_rows]},
        ],
        "cleaning_totals": dict(batches) if batches else {"ing": 0, "imp": 0, "dup": 0, "syn": 0, "conf": 0},
        "adaption_runs": run_list,
        "benchmark_summary_path": str(DOCS_DIR / "BENCHMARK_REPORT.md"),
    }


@router.post("/eval/run")
async def api_run_eval(req: EvalRunRequest) -> dict[str, Any]:
    return await run_in_threadpool(
        lambda: run_benchmark(eval_scope=req.eval_scope, include_stress_ablation=req.include_stress_ablation)
    )


@router.get("/eval/results")
def api_get_eval_results(history_limit: int = Query(default=10, ge=1, le=500)) -> dict[str, Any]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM benchmark_history ORDER BY created_at DESC LIMIT ?",
        (history_limit,),
    ).fetchall()
    parsed = []
    for r in rows:
        d = dict(r)
        d["ssl_enabled"] = bool(d["ssl_enabled"])
        d["metrics_detail"] = json.loads(d.pop("metrics_detail_json") or "{}")
        parsed.append(d)
    return {"latest": parsed[0] if parsed else None, "history": parsed}


@router.post("/admin/register_prototype")
def api_register_prototype(req: RegisterPrototypeRequest) -> dict[str, Any]:
    prompt = req.text_prompt_for_bioclip or VISION_EMBEDDER.tree_of_life_prompt(
        req.taxonomic_order, req.taxonomic_family, req.taxonomic_genus, req.scientific_name, req.common_name
    )
    vec = VISION_EMBEDDER.encode_texts([prompt])[0]

    # Optionally bootstrap vision/audio vector from an existing discovery observation
    audio_blob = None
    if req.source_obs_id:
        conn = get_connection()
        src = conn.execute("SELECT audio_embed_vec, vision_embed_vec FROM detections WHERE obs_id = ?", (req.source_obs_id,)).fetchone()
        if src:
            if src["vision_embed_vec"]:
                vec_blob = src["vision_embed_vec"]
            else:
                vec_blob = pack_vector(vec)
            audio_blob = src["audio_embed_vec"]
        else:
            vec_blob = pack_vector(vec)
    else:
        vec_blob = pack_vector(vec)

    with transaction() as conn:
        conn.execute(
            """
            INSERT INTO species_reference (
                taxon_id, scientific_name, common_name, taxonomic_order, taxonomic_family,
                taxonomic_genus, elevation_min_m, elevation_max_m, habitats_json, diel_pattern,
                source_origin, audio_proto_vec, vision_proto_vec, is_held_out, is_threat_class, prototype_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'hot_swap_admin', ?, ?, 0, ?, 1)
            ON CONFLICT(taxon_id) DO UPDATE SET
                scientific_name = excluded.scientific_name,
                common_name = excluded.common_name,
                taxonomic_order = excluded.taxonomic_order,
                taxonomic_family = excluded.taxonomic_family,
                taxonomic_genus = excluded.taxonomic_genus,
                elevation_min_m = excluded.elevation_min_m,
                elevation_max_m = excluded.elevation_max_m,
                habitats_json = excluded.habitats_json,
                diel_pattern = excluded.diel_pattern,
                source_origin = excluded.source_origin,
                audio_proto_vec = excluded.audio_proto_vec,
                vision_proto_vec = excluded.vision_proto_vec,
                is_held_out = excluded.is_held_out,
                is_threat_class = excluded.is_threat_class,
                prototype_version = species_reference.prototype_version + 1
            """,
            (
                req.taxon_id,
                req.scientific_name,
                req.common_name,
                req.taxonomic_order,
                req.taxonomic_family,
                req.taxonomic_genus,
                req.elevation_min_m,
                req.elevation_max_m,
                json.dumps(req.habitats),
                req.diel_pattern,
                audio_blob,
                vec_blob,
                int(req.is_threat_class),
            ),
        )
        ver_row = conn.execute(
            "SELECT prototype_version FROM species_reference WHERE taxon_id = ?",
            (req.taxon_id,),
        ).fetchone()
    return {
        "taxon_id": req.taxon_id,
        "scientific_name": req.scientific_name,
        "common_name": req.common_name,
        "taxonomic_family": req.taxonomic_family,
        "has_audio_proto": audio_blob is not None,
        "has_vision_proto": True,
        "is_held_out": False,
        "is_threat_class": req.is_threat_class,
        "prototype_version": int(ver_row["prototype_version"]) if ver_row else 1,
    }


@router.get("/admin/prototypes")
def api_list_prototypes() -> list[dict[str, Any]]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM species_reference ORDER BY is_held_out, taxon_id").fetchall()
    return [
        {
            "taxon_id": r["taxon_id"],
            "scientific_name": r["scientific_name"],
            "common_name": r["common_name"],
            "taxonomic_family": r["taxonomic_family"],
            "has_audio_proto": r["audio_proto_vec"] is not None,
            "has_vision_proto": r["vision_proto_vec"] is not None,
            "is_held_out": bool(r["is_held_out"]),
            "is_threat_class": bool(r["is_threat_class"]),
            "prototype_version": r["prototype_version"],
        }
        for r in rows
    ]

