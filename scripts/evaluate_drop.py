"""12 AM Universal Held-Out Evaluation & Question/Dataset Drop CLI (Zero Training)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

# Force strict frozen evaluation mode before importing canopy modules
os.environ["CANOPY_EVAL_FROZEN"] = "1"

from canopy.api.mission_routes import evaluate_drop_payload  # noqa: E402
from canopy.config import CONFIG, DATA_DIR  # noqa: E402
from canopy.db import init_db  # noqa: E402
from canopy.ingest.schema_adapter import load_tabular_file, scan_folder_drop  # noqa: E402


def run_cli(source: Path, drop_name: str, output: Path | None, persist: bool) -> dict[str, Any]:
    init_db()
    CONFIG.eval_frozen_mode = True
    pre_checksum = CONFIG.state_checksum()

    rows: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []
    input_mode = "MIXED_DROP"

    if source.is_dir():
        scanned = scan_folder_drop(source, source_split="midnight_drop")
        for rec in scanned:
            if "question" in rec or "question_text" in rec:
                questions.append(rec)
            else:
                rows.append(rec)
    elif source.suffix.lower() in {".json", ".jsonl"}:
        if source.suffix.lower() == ".jsonl":
            items = [json.loads(l) for l in source.read_text(encoding="utf-8").splitlines() if l.strip()]
        else:
            raw = json.loads(source.read_text(encoding="utf-8"))
            items = raw if isinstance(raw, list) else raw.get("questions") or raw.get("rows") or [raw]
        for obj in items:
            if isinstance(obj, dict) and ("question" in obj or "question_text" in obj):
                questions.append(obj)
            elif isinstance(obj, dict):
                rows.append(obj)
        input_mode = "TEXT_QUESTION" if questions and not rows else "TABULAR_ROWS"
    elif source.suffix.lower() in {".csv", ".parquet"}:
        df = load_tabular_file(source)
        for rec in df.to_dict(orient="records"):
            if "question" in rec or "question_text" in rec:
                questions.append(rec)
            else:
                rows.append(rec)
        input_mode = "TEXT_QUESTION" if questions and not rows else "TABULAR_ROWS"
    else:
        raise ValueError(f"Unsupported drop path: {source}")

    result = evaluate_drop_payload(
        drop_name=drop_name,
        input_mode=input_mode,
        rows=rows,
        questions=questions,
        persist_to_db=persist,
        run_discovery_clustering=persist,
    )
    post_checksum = CONFIG.state_checksum()
    if pre_checksum != post_checksum:
        raise RuntimeError("Zero-leakage invariant failed: model checksum changed during evaluation!")

    out_path = output or (DATA_DIR / f"eval_drop_{drop_name}_results.json")
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[evaluate_drop] items={result['items_processed']}, checksum={post_checksum[:12]}, saved={out_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-train CANOPY-OS evaluation on 12 AM drop.")
    parser.add_argument("--source", type=Path, required=True, help="Folder, CSV, JSON, JSONL, or Parquet drop.")
    parser.add_argument("--name", type=str, default="12am_eval_drop")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-persist", action="store_true")
    args = parser.parse_args()
    run_cli(args.source, args.name, args.output, persist=not args.no_persist)


if __name__ == "__main__":
    main()

