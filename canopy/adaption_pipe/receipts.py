"""Immutable JSON receipt storage and SQLite adaption_runs logging."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from canopy.config import ADAPTION_RECEIPTS_DIR
from canopy.db import transaction


def record_adaption_receipt(
    *,
    run_type: str,
    purpose: str,
    row_count: int = 0,
    dataset_id: str | None = None,
    model_id: str | None = None,
    base_model: str | None = None,
    training_method: str | None = None,
    score_before: float | None = None,
    score_after: float | None = None,
    grade_before: str | None = None,
    grade_after: str | None = None,
    improvement_percent: float | None = None,
    percentile_after: float | None = None,
    target_win_rate: float | None = None,
    achieved_win_rate: float | None = None,
    credits_used: float = 0.0,
    artifact_path: str = "",
    extra: dict[str, Any] | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Persist immutable receipt JSON and insert/replace row in SQLite adaption_runs."""
    run_id = f"run_{run_type}_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    receipt = {
        "receipt_version": "1.0",
        "run_id": run_id,
        "run_type": run_type,
        "dataset_id": dataset_id,
        "model_id": model_id,
        "base_model": base_model,
        "training_method": training_method,
        "purpose": purpose,
        "row_count": int(row_count),
        "score_before": score_before,
        "score_after": score_after,
        "grade_before": grade_before,
        "grade_after": grade_after,
        "improvement_percent": improvement_percent,
        "percentile_after": percentile_after,
        "target_win_rate": target_win_rate,
        "achieved_win_rate": achieved_win_rate,
        "credits_used": float(credits_used),
        "artifact_path": artifact_path,
        "extra": extra or {},
        "timestamp": ts,
    }
    ADAPTION_RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    receipt_file = ADAPTION_RECEIPTS_DIR / f"{run_id}.json"
    receipt_file.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    with transaction(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO adaption_runs (
                run_id, run_type, dataset_id, model_id, base_model, training_method,
                purpose, row_count, score_before, score_after, grade_before, grade_after,
                improvement_percent, percentile_after, target_win_rate, achieved_win_rate,
                credits_used, receipt_json, artifact_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                run_type,
                dataset_id,
                model_id,
                base_model,
                training_method,
                purpose,
                int(row_count),
                score_before,
                score_after,
                grade_before,
                grade_after,
                improvement_percent,
                percentile_after,
                target_win_rate,
                achieved_win_rate,
                float(credits_used),
                json.dumps(receipt),
                artifact_path or str(receipt_file),
                ts,
            ),
        )
    return receipt

