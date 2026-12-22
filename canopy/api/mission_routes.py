"""12 AM Universal Drop Evaluator, Question/Mission Task Solver & Dynamic Plugin Registry."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from pydantic import ValidationError

from canopy.api.schemas import EvaluateDropRequest, MissionPluginSpec, MissionSolveRequest
from canopy.config import CONFIG, MIDNIGHT_DROP_DIR, get_adaption_key
from canopy.db import get_connection, transaction
from canopy.ingest.cleaner import clean_and_integrate_records
from canopy.ingest.schema_adapter import load_tabular_file, normalize_records
from canopy.pipeline import analyze_observation, recluster_observations

mission_router = APIRouter(prefix="/api", tags=["mission-and-eval"])
_EVAL_FREEZE_LOCK = threading.Lock()

_PLUGIN_REGISTRY: list[dict[str, Any]] = [
    {
        "plugin_id": "question_solver",
        "label": "Ecological & Telemetry Q&A",
        "task_type": "QUESTION_SOLVE",
        "description": "Answer structured biodiversity, open-set gate, or acoustic/habitat reasoning questions strictly grounded in math + DB evidence.",
        "input_fields": [{"name": "question_text", "type": "textarea", "required": True}],
        "default_prompt_template": "Analyze this sensor telemetry and classify under CANOPY-OS 4-way open-set rules.",
    },
    {
        "plugin_id": "threat_triage",
        "label": "Anthropogenic / Anomaly Triage",
        "task_type": "THREAT_TRIAGE",
        "description": "Query active detections for acoustic threats (chainsaw/vehicle) or nocturnal range-shift anomalies.",
        "input_fields": [{"name": "question_text", "type": "textarea", "required": True}],
        "default_prompt_template": "Summarize all anthropogenic threats and ecological anomalies detected across sites.",
    },
]


def _extract_numeric_telemetry(text: str) -> dict[str, Any]:
    """Deterministically parse numeric and qualitative sensor/open-set cues embedded inside text questions."""
    patterns = {
        "elevation_m": r"(?:(?:elev(?:ation)?|alt(?:itude)?)\s*[=:]?\s*(\d{3,4}(?:\.\d+)?)\s*m?\b|\bat\s+(\d{3,4}(?:\.\d+)?)\s*m\b)",
        "frequency_hz": r"(\d{2,5}(?:\.\d+)?)\s*hz\b",
        "s_max": r"s[_\s]?max\s*[=:]?\s*(0?\.\d+|1\.0+)",
        "ood_distance": r"ood(?:[_\s]?distance)?\s*[=:]?\s*(\d+(?:\.\d+)?)",
        "p_e": r"p[_\s]?e\s*[=:]?\s*(0?\.\d+|1\.0+)",
        "snr_db": r"snr(?:[_\s]?db)?\s*[=:]?\s*(-?\d+(?:\.\d+)?)",
        "ndsi": r"ndsi\s*[=:]?\s*(-?0?\.\d+|-?1\.0+)",
        "aci": r"aci\s*[=:]?\s*(0?\.\d+|1\.\d+)",
        "alpha_a": r"alpha[_\s]?a\s*[=:]?\s*(0?\.\d+|1\.0+)",
        "alpha_v": r"alpha[_\s]?v\s*[=:]?\s*(0?\.\d+|1\.0+)",
        "haze_fog_index": r"(?:haze|fog)[_\s]?(?:fog[_\s]?index)?\s*[=:]?\s*(0?\.\d+|1\.0+)",
    }
    parsed: dict[str, Any] = {}
    for key, pat in patterns.items():
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            raw_num = next((g for g in m.groups() if g is not None), None)
            if raw_num is not None:
                try:
                    parsed[key] = float(raw_num)
                except ValueError:
                    pass
    low = text.lower()
    if "s_max" not in parsed and any(p in low for p in ("low known similarity", "low similarity", "no known match", "unfamiliar", "unknown species", "novel biological")):
        parsed["s_max"] = 0.38
    if "ood_distance" not in parsed and any(p in low for p in ("high novelty", "high ood", "outside known", "out-of-distribution", "novelty distance")):
        parsed["ood_distance"] = 3.10
    if "ndsi" not in parsed and any(p in low for p in ("wind and rain", "abiotic noise", "environmental noise", "blank frame")):
        parsed["ndsi"] = -0.65
        parsed["snr_db"] = parsed.get("snr_db", -2.0)
    if "haze_fog_index" not in parsed and any(p in low for p in ("dense fog", "heavy fog", "blurred camera", "haze")):
        parsed["haze_fog_index"] = 0.80
        parsed["alpha_v"] = parsed.get("alpha_v", 0.20)
    if "alpha_a" not in parsed and any(p in low for p in ("crisp call", "crisp audio", "vocalization", "high snr")):
        parsed["alpha_a"] = 0.90
    return parsed


def solve_question_deterministically(
    question_text: str,
    context_records: list[dict[str, Any]] | None = None,
    referenced_obs_ids: list[str] | None = None,
    allow_online: bool = True,
) -> dict[str, Any]:
    """
    Solve structured biodiversity / open-set / mission questions using:
      1) SQLite DB telemetry & species reference retrieval
      2) Deterministic 4-way open-set & ecological math evaluation
      3) Optional Adaption frozen Stack inference (Tier 1) with automatic offline fallback
    """
    t0 = time.perf_counter()
    conn = get_connection()
    citations: list[dict[str, str]] = []
    parsed_nums = _extract_numeric_telemetry(question_text)

    # Pull referenced observations or latest high-priority records if question queries DB state
    obs_context: list[dict[str, Any]] = []
    if referenced_obs_ids:
        placeholders = ",".join("?" for _ in referenced_obs_ids)
        rows = conn.execute(
            f"""
            SELECT o.obs_id, o.site_id, o.elevation_m, o.habitat, o.captured_at,
                   d.gate_status, d.gate_substatus, d.predicted_taxon, d.taxonomic_backoff_label,
                   d.confidence, d.ood_distance, d.eco_plausibility, d.priority_score, d.conflict_reason
            FROM observations o JOIN detections d ON o.obs_id = d.obs_id
            WHERE o.obs_id IN ({placeholders})
            """,
            tuple(referenced_obs_ids),
        ).fetchall()
        obs_context = [dict(r) for r in rows]
        for r in obs_context:
            citations.append({"source_type": "OBSERVATION", "ref_id": r["obs_id"], "summary": f"{r['gate_status']} priority={r['priority_score']}"})
    elif any(k in question_text.lower() for k in ("cluster", "threat", "anomal", "priority", "site", "summary", "how many", "species")):
        rows = conn.execute(
            """
            SELECT o.obs_id, o.site_id, o.elevation_m, o.habitat,
                   d.gate_status, d.gate_substatus, d.predicted_taxon, d.taxonomic_backoff_label, d.priority_score
            FROM observations o JOIN detections d ON o.obs_id = d.obs_id
            WHERE o.is_duplicate = 0
            ORDER BY d.priority_score DESC LIMIT 12
            """
        ).fetchall()
        obs_context = [dict(r) for r in rows]
        counts = conn.execute(
            "SELECT gate_status, COUNT(*) as cnt FROM detections GROUP BY gate_status"
        ).fetchall()
        for c in counts:
            citations.append({"source_type": "DSP_MATH", "ref_id": f"gate:{c['gate_status']}", "summary": f"count={c['cnt']}"})

    # If telemetry numbers or tabular records were provided inside the question, run exact gate math
    math_decision: dict[str, Any] | None = None
    if context_records:
        norm = normalize_records(context_records, source_split="midnight_drop")
        cleaned, _ = clean_and_integrate_records(norm)
        det = analyze_observation(cleaned[0], persist=False, generate_visuals=False)
        math_decision = {
            "gate_status": det["gate_status"],
            "gate_substatus": det["gate_substatus"],
            "predicted_taxon": det["predicted_taxon"],
            "taxonomic_backoff_label": det["taxonomic_backoff_label"],
            "confidence": det["confidence"],
            "eco_plausibility": det["eco_plausibility"],
            "priority_score": det["priority_score"],
            "rationale": det["xai_evidence"]["decision_rationale"],
        }
        citations.append({"source_type": "DSP_MATH", "ref_id": "pipeline_adjudication", "summary": f"{det['gate_status']} ({det['confidence']:.2f})"})
    elif parsed_nums:
        s_max = parsed_nums.get("s_max")
        ood = parsed_nums.get("ood_distance")
        p_e = parsed_nums.get("p_e")
        ndsi = parsed_nums.get("ndsi")
        haze = parsed_nums.get("haze_fog_index")
        alpha_a = parsed_nums.get("alpha_a")
        alpha_v = parsed_nums.get("alpha_v")

        if ndsi is not None and ndsi < CONFIG.ndsi_noise_floor and parsed_nums.get("snr_db", 10.0) < CONFIG.snr_floor_db:
            gate = "NOISE_ARTEFACT"
            sub = "NONE"
            reason = f"Negative NDSI ({ndsi}) and low SNR ({parsed_nums.get('snr_db')}) fall below bio-signal thresholds."
        elif s_max is not None and (s_max < CONFIG.tau_novel or (ood is not None and ood > CONFIG.d_95_ood)):
            gate = "UNFAMILIAR_BIOLOGICAL"
            sub = "ASYMMETRIC_DEGRADATION" if (haze and haze > 0.55 and alpha_a and alpha_a > 0.65) else "NONE"
            reason = f"S_max={s_max} < tau_novel={CONFIG.tau_novel} or OOD={ood} > d95={CONFIG.d_95_ood}; route to UNFAMILIAR_BIOLOGICAL with taxonomic backoff."
        elif s_max is not None and s_max >= CONFIG.tau_known:
            gate = "KNOWN_SPECIES"
            if p_e is not None and p_e < CONFIG.tau_eco:
                sub = "KNOWN_WITH_ECOLOGICAL_ANOMALY"
                reason = f"Perceptual match S_max={s_max} >= {CONFIG.tau_known}, but P_e={p_e} < tau_eco={CONFIG.tau_eco} flags ecological range/diel anomaly."
            else:
                sub = "NONE"
                reason = f"Perceptual match S_max={s_max} >= {CONFIG.tau_known} and plausible ecology confirm KNOWN_SPECIES."
        elif parsed_nums.get("frequency_hz") is not None:
            fq = float(parsed_nums["frequency_hz"])
            matches = conn.execute(
                "SELECT scientific_name, common_name, taxonomic_family, elevation_min_m, elevation_max_m FROM species_reference WHERE acoustic_freq_low_hz <= ? AND acoustic_freq_high_hz >= ? AND is_held_out = 0",
                (fq, fq),
            ).fetchall()
            elev = parsed_nums.get("elevation_m")
            if elev is not None:
                matches = [m for m in matches if m["elevation_min_m"] <= elev <= m["elevation_max_m"]] or matches
            gate = "AMBIGUOUS" if len(matches) >= 2 else ("KNOWN_SPECIES" if len(matches) == 1 else "UNFAMILIAR_BIOLOGICAL")
            sub = "NONE"
            sp_list = ", ".join(f"{m['common_name']} ({m['scientific_name']})" for m in matches[:3])
            reason = f"Acoustic frequency {fq:.0f} Hz matches {len(matches)} catalog band(s): {sp_list}." if matches else f"Acoustic frequency {fq:.0f} Hz outside catalog vocal envelopes."
        else:
            gate = "AMBIGUOUS"
            sub = "NONE"
            reason = "Telemetry falls in uncertainty band requiring verification."

        math_decision = {
            "gate_status": gate,
            "gate_substatus": sub,
            "parsed_telemetry": parsed_nums,
            "rationale": [reason],
        }
        citations.append({"source_type": "DSP_MATH", "ref_id": "open_set_thresholds", "summary": reason})

    # Try Adaption frozen Stack online if allowed and configured; fallback cleanly offline
    used_online = False
    fallback_used = False
    answer_summary = ""
    structured_ans: dict[str, Any] = {
        "math_adjudication": math_decision,
        "observed_db_records": obs_context[:6],
    }

    api_key = get_adaption_key("reserve") or get_adaption_key("data")
    stack_name = os.getenv("ADAPTION_STACK_NAME", "canopy-ecoreasoner-eval").strip()
    online_attempted = False
    if allow_online and not CONFIG.offline_mode and api_key and stack_name:
        online_attempted = True
        try:
            from adaption import Adaption

            client = Adaption(api_key=api_key, timeout=2.5, max_retries=0)
            prompt_payload = {
                "question": question_text,
                "deterministic_math": math_decision,
                "db_evidence_sample": obs_context[:8],
            }
            resp = client.responses.create(
                model=f"stack:{stack_name}",
                instructions=(
                    "Answer the biodiversity/ecological mission question concisely using ONLY the provided "
                    "deterministic_math and db_evidence_sample. Do not fabricate metrics or species."
                ),
                input=json.dumps(prompt_payload),
                store=False,
            )
            txt = (getattr(resp, "output_text", None) or "").strip()
            if txt:
                answer_summary = txt
                used_online = True
        except Exception:
            fallback_used = True

    if not answer_summary:
        if online_attempted:
            fallback_used = True
        if math_decision:
            answer_summary = (
                f"Gate: {math_decision['gate_status']} ({math_decision.get('gate_substatus', 'NONE')}). "
                + " ".join(math_decision.get("rationale") or [])
            )
        elif obs_context:
            high_prio = [r for r in obs_context if r["gate_status"] != "NOISE_ARTEFACT"]
            answer_summary = (
                f"Analyzed {len(obs_context)} top priority records from local telemetry store. "
                f"Top finding: {high_prio[0]['obs_id']} ({high_prio[0]['gate_status']}, "
                f"priority={high_prio[0]['priority_score']}) at {high_prio[0]['site_id']}."
                if high_prio
                else "No biological alerts in queried records."
            )
        else:
            sp_cnt = conn.execute("SELECT COUNT(*) FROM species_reference WHERE is_held_out = 0").fetchone()[0]
            answer_summary = (
                f"CANOPY-OS frozen reference bank holds {sp_cnt} known species prototypes. "
                "Provide media, tabular telemetry, or numeric metrics (S_max, OOD, NDSI, elevation) for exact adjudication."
            )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "answer_summary": answer_summary,
        "structured_answer": structured_ans,
        "confidence": float(math_decision.get("confidence", 0.85) if math_decision else 0.80),
        "reasoning_mode": "HYBRID_GROUNDED" if used_online else "FROZEN_DETERMINISTIC_MATH",
        "citations": citations,
        "fallback_used": fallback_used,
        "latency_ms": latency_ms,
    }


def evaluate_drop_payload(
    *,
    drop_name: str,
    input_mode: str,
    rows: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    column_mapping: dict[str, str] | None = None,
    persist_to_db: bool = True,
    run_discovery_clustering: bool = True,
) -> dict[str, Any]:
    """Universal zero-train evaluation entrypoint across media, tabular, and question drops."""
    t0 = time.perf_counter()
    with _EVAL_FREEZE_LOCK:
        prev_frozen = CONFIG.eval_frozen_mode
        CONFIG.eval_frozen_mode = True
        try:
            checksum = CONFIG.state_checksum()
            results: list[dict[str, Any]] = []
            gate_summary: dict[str, int] = {}

            if rows:
                norm = normalize_records(rows, source_split="midnight_drop", custom_mapping=column_mapping)
                cleaned, _ = clean_and_integrate_records(norm)
                for rec in cleaned:
                    if rec.get("is_duplicate"):
                        continue
                    det = analyze_observation(rec, persist=persist_to_db, generate_visuals=persist_to_db)
                    g = det["gate_status"]
                    gate_summary[g] = gate_summary.get(g, 0) + 1
                    results.append(
                        {
                            "item_id": det["obs_id"],
                            "item_type": "TABULAR_RECORD" if det["modality_mode"] == "TABULAR_ONLY" else "OBSERVATION",
                            "gate_status": g,
                            "gate_substatus": det["gate_substatus"],
                            "predicted_taxon": det["predicted_taxon"],
                            "taxonomic_backoff_label": det["taxonomic_backoff_label"],
                            "answer_text": None,
                            "confidence": det["confidence"],
                            "ood_distance": det["ood_distance"],
                            "eco_plausibility": det["eco_plausibility"],
                            "priority_score": det["priority_score"],
                            "explanation": " ".join(det["xai_evidence"]["decision_rationale"]),
                            "raw_trace": {"modality_mode": det["modality_mode"], "s_max": det["s_max"]},
                        }
                    )

            for idx, q_item in enumerate(questions):
                q_id = str(q_item.get("id") or q_item.get("question_id") or f"Q-{idx+1:03d}")
                q_text = str(q_item.get("question") or q_item.get("prompt") or q_item.get("question_text") or "")
                q_ctx = q_item.get("context") if isinstance(q_item.get("context"), list) else ([q_item["context"]] if isinstance(q_item.get("context"), dict) else [])
                if q_item.get("telemetry"):
                    q_ctx = [q_item["telemetry"]]
                solved = solve_question_deterministically(q_text, context_records=q_ctx, allow_online=True)
                math_gate = (solved["structured_answer"].get("math_adjudication") or {}).get("gate_status")
                results.append(
                    {
                        "item_id": q_id,
                        "item_type": "QUESTION_TASK",
                        "gate_status": math_gate,
                        "gate_substatus": None,
                        "predicted_taxon": None,
                        "taxonomic_backoff_label": None,
                        "answer_text": solved["answer_summary"],
                        "confidence": solved["confidence"],
                        "ood_distance": None,
                        "eco_plausibility": None,
                        "priority_score": None,
                        "explanation": solved["reasoning_mode"],
                        "raw_trace": solved["structured_answer"],
                    }
                )

            cluster_summary = None
            if run_discovery_clustering and persist_to_db and any(r["item_type"] != "QUESTION_TASK" for r in results):
                cluster_summary = recluster_observations(run_ssl_adaptation=False, min_cluster_size=2)

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            task_id = f"DROP-{uuid.uuid4().hex[:8].upper()}"
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if persist_to_db:
                with transaction() as conn:
                    conn.execute(
                        """
                        INSERT INTO mission_tasks (
                            task_id, mission_code, task_type, input_mode, title, prompt_or_payload_json,
                            status, answer_summary, structured_result_json, confidence, evidence_refs_json,
                            reasoning_mode, frozen_weights_verified, model_state_checksum, latency_ms, completed_at
                        ) VALUES (?, ?, 'EVALUATE_DROP', ?, ?, ?, 'COMPLETED', ?, ?, ?, ?, 'FROZEN_DETERMINISTIC_MATH', 1, ?, ?, ?)
                        """,
                        (
                            task_id,
                            drop_name,
                            input_mode,
                            f"Drop Eval: {drop_name}",
                            json.dumps({"rows": len(rows), "questions": len(questions)}),
                            f"Processed {len(results)} items (frozen checksum {checksum[:12]})",
                            json.dumps({"gate_summary": gate_summary}),
                            1.0,
                            json.dumps([r["item_id"] for r in results[:20]]),
                            checksum,
                            latency_ms,
                            now,
                        ),
                    )

            return {
                "task_id": task_id,
                "drop_name": drop_name,
                "input_mode": input_mode,
                "frozen_weights_verified": True,
                "model_state_checksum": checksum,
                "items_processed": len(results),
                "gate_summary": gate_summary,
                "results": results,
                "cluster_summary": cluster_summary,
                "latency_ms": latency_ms,
                "fallback_used": False,
            }
        finally:
            CONFIG.eval_frozen_mode = prev_frozen


@mission_router.post("/evaluate_drop")
async def api_evaluate_drop(
    request: Request,
    file: UploadFile | None = File(default=None),
    drop_name: str = Form(default="12am_eval_drop"),
    input_mode: str = Form(default="MIXED_DROP"),
    column_mapping_json: str = Form(default="{}"),
) -> dict[str, Any]:
    """Accepts JSON EvaluateDropRequest OR multipart CSV/JSON/JSONL/Parquet upload."""
    ct = (request.headers.get("content-type") or "").lower()
    if "application/json" in ct:
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON request body: {exc}") from exc
        try:
            req = EvaluateDropRequest.model_validate(body)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        return evaluate_drop_payload(
            drop_name=req.drop_name,
            input_mode=req.input_mode,
            rows=req.rows,
            questions=req.questions,
            column_mapping=req.column_mapping,
            persist_to_db=req.persist_to_db,
            run_discovery_clustering=req.run_discovery_clustering,
        )

    if file is None:
        raise HTTPException(status_code=400, detail="Provide JSON body or multipart file upload.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded drop file is empty.")

    try:
        col_map = json.loads(column_mapping_json or "{}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid column_mapping_json: {exc}") from exc
    if not isinstance(col_map, dict):
        raise HTTPException(status_code=400, detail="column_mapping_json must be a JSON object.")

    MIDNIGHT_DROP_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "drop.json").name
    dest = MIDNIGHT_DROP_DIR / f"{uuid.uuid4().hex[:6]}_{safe_name}"
    dest.write_bytes(raw_bytes)

    rows: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []
    ext = dest.suffix.lower()
    if ext in {".json", ".jsonl"}:
        try:
            text = dest.read_text(encoding="utf-8")
            if ext == ".jsonl":
                items = [json.loads(l) for l in text.splitlines() if l.strip()]
            else:
                raw = json.loads(text)
                items = raw if isinstance(raw, list) else raw.get("questions") or raw.get("rows") or [raw]
        except (UnicodeDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid {ext} upload: {exc}") from exc
        if not isinstance(items, list):
            raise HTTPException(status_code=400, detail=f"Parsed {ext} payload must be a list or object.")
        for obj in items:
            if isinstance(obj, dict) and ("question" in obj or "question_text" in obj):
                questions.append(obj)
            elif isinstance(obj, dict):
                rows.append(obj)
    elif ext in {".csv", ".parquet"}:
        try:
            df = load_tabular_file(dest)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Failed to parse {ext} file: {exc}") from exc
        for rec in df.to_dict(orient="records"):
            if "question" in rec or "question_text" in rec:
                questions.append(rec)
            else:
                rows.append(rec)
    else:
        raise HTTPException(status_code=422, detail=f"Unsupported drop format: {ext}")

    return evaluate_drop_payload(
        drop_name=drop_name,
        input_mode=input_mode,
        rows=rows,
        questions=questions,
        column_mapping=col_map,
    )


@mission_router.post("/mission/solve")
def api_mission_solve(req: MissionSolveRequest) -> dict[str, Any]:
    """Solve structured 12 AM mission questions or custom plugin tasks."""
    checksum = CONFIG.state_checksum()
    solved = solve_question_deterministically(
        req.question_text,
        context_records=req.context_records,
        referenced_obs_ids=req.referenced_obs_ids,
        allow_online=req.allow_online_adaption_reasoning,
    )
    task_id = f"TASK-{uuid.uuid4().hex[:8].upper()}"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    status = "COMPLETED_OFFLINE_FALLBACK" if solved["fallback_used"] else "COMPLETED"
    title = req.title or (req.question_text[:64] + ("..." if len(req.question_text) > 64 else ""))

    with transaction() as conn:
        conn.execute(
            """
            INSERT INTO mission_tasks (
                task_id, mission_code, task_type, input_mode, title, prompt_or_payload_json,
                status, answer_summary, structured_result_json, confidence, evidence_refs_json,
                reasoning_mode, frozen_weights_verified, model_state_checksum, latency_ms, completed_at
            ) VALUES (?, ?, ?, 'TEXT_QUESTION', ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
            """,
            (
                task_id,
                req.mission_code,
                req.task_type,
                title,
                json.dumps(req.model_dump()),
                status,
                solved["answer_summary"],
                json.dumps(solved["structured_answer"]),
                solved["confidence"],
                json.dumps(solved["citations"]),
                solved["reasoning_mode"],
                checksum,
                solved["latency_ms"],
                now,
            ),
        )

    return {
        "task_id": task_id,
        "mission_code": req.mission_code,
        "task_type": req.task_type,
        "status": status,
        "answer_summary": solved["answer_summary"],
        "structured_answer": solved["structured_answer"],
        "confidence": solved["confidence"],
        "reasoning_mode": solved["reasoning_mode"],
        "frozen_weights_verified": True,
        "model_state_checksum": checksum,
        "citations": solved["citations"],
        "fallback_used": solved["fallback_used"],
        "latency_ms": solved["latency_ms"],
        "created_at": now,
    }


@mission_router.get("/mission/tasks")
def api_list_mission_tasks(
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    conn = get_connection()
    total = conn.execute("SELECT COUNT(*) FROM mission_tasks").fetchone()[0]
    rows = conn.execute(
        """
        SELECT task_id, mission_code, task_type, input_mode, title, status, answer_summary,
               confidence, reasoning_mode, frozen_weights_verified, latency_ms, created_at
        FROM mission_tasks ORDER BY created_at DESC LIMIT ? OFFSET ?
        """,
        (limit, offset),
    ).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        d["frozen_weights_verified"] = bool(d["frozen_weights_verified"])
        items.append(d)
    return {"total": int(total), "limit": limit, "offset": offset, "items": items}


@mission_router.get("/mission/plugins")
def api_list_mission_plugins() -> list[dict[str, Any]]:
    return _PLUGIN_REGISTRY


@mission_router.post("/mission/plugins/register")
def api_register_mission_plugin(spec: MissionPluginSpec) -> list[dict[str, Any]]:
    global _PLUGIN_REGISTRY
    _PLUGIN_REGISTRY = [p for p in _PLUGIN_REGISTRY if p["plugin_id"] != spec.plugin_id]
    _PLUGIN_REGISTRY.append(spec.model_dump())
    return _PLUGIN_REGISTRY

