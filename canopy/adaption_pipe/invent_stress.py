"""Pillar 2: Synthetic adversarial stress & QA dataset generation via Adaption Invent."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from canopy.adaption_pipe.adapt_data import _assert_not_frozen
from canopy.adaption_pipe.receipts import record_adaption_receipt
from canopy.config import ADAPTION_WORK_DIR, DATA_DIR, get_adaption_key

INVENT_PROMPT = (
    "Generate structured ecological intelligence training pairs for montane biodiversity monitoring "
    "(Western Ghats / Nilgiris style telemetry). Cover six balanced scenarios: "
    "(1) overlapping multi-band bioacoustic calls, "
    "(2) heavy fog/motion-blur camera traps paired with crisp audio, "
    "(3) wind/rain/swaying-foliage noise decoys vs chainsaw/vehicle/gunshot threats, "
    "(4) missing-modality ambiguous gray-zone observations, "
    "(5) elevation/diel range-shift anomalies on known species, and "
    "(6) direct question-answering tasks on species ecology, open-set thresholds, and taxonomic backoff. "
    "Every completion must be strict JSON citing only numerical telemetry present in the prompt."
)


def run_invent_stress_generation(
    rows: int = 450,
    credit_budget_cap: float = 220.0,
    run_tag: str = "v1",
) -> dict[str, Any]:
    """
    Generate synthetic adversarial & QA scenarios on key_role='train' with estimate=True guard.
    Splits deterministically by prompt SHA-256 into 85% train / 15% held-out stress eval.
    """
    _assert_not_frozen()
    api_key = get_adaption_key("train")
    if not api_key:
        raise RuntimeError("Missing ADAPTION_KEY_TRAIN / ADAPTION_API_KEY in .env")

    from adaption import Adaption

    client = Adaption(api_key=api_key)
    est = client.datasets.invent(
        dataset_prompt=INVENT_PROMPT,
        rows=rows,
        training_type="instruction_dataset",
        estimate=True,
    )
    est_credits = float(getattr(est, "estimated_credits_consumed", 0.0) or 0.0)
    avail = float(getattr(est, "available_credits", 1250.0) or 1250.0)
    if est_credits > credit_budget_cap or est_credits > avail * 0.45:
        rows = max(150, int(rows * (min(credit_budget_cap, avail * 0.30) / max(est_credits, 1.0))))

    job = client.datasets.invent(
        name=f"canopy-invent-adversarial-qa-{run_tag}",
        dataset_prompt=INVENT_PROMPT,
        rows=rows,
        training_type="instruction_dataset",
    )
    dataset_id = getattr(job, "dataset_id", None) or getattr(job, "id", None)

    for _ in range(120):
        ds = client.datasets.get(dataset_id)
        status = str(getattr(ds, "status", "")).lower()
        if status in {"succeeded", "completed", "ready"}:
            break
        if status in {"failed", "error"}:
            raise RuntimeError(f"Adaption Invent failed for {dataset_id}")
        time.sleep(5.0)

    raw_path = ADAPTION_WORK_DIR / f"invent_raw_{run_tag}.jsonl"
    dl = client.datasets.download(dataset_id, file_format="jsonl")
    if isinstance(dl, (bytes, bytearray)):
        raw_path.write_bytes(dl)
    else:
        import httpx

        resp = httpx.get(str(dl), timeout=60.0)
        resp.raise_for_status()
        raw_path.write_bytes(resp.content)

    # Deduplicated 85% SFT train / 15% stress eval split
    train_path = ADAPTION_WORK_DIR / f"invent_train_{run_tag}.jsonl"
    eval_path = DATA_DIR / "eval_stress_scenarios.jsonl"
    train_lines: list[str] = []
    eval_lines: list[str] = []
    seen_hashes: set[str] = set()

    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        p_txt = str(obj.get("prompt", ""))
        h = hashlib.sha256(p_txt.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        bucket = int(h[:8], 16) % 100
        clean_line = json.dumps({"prompt": obj.get("prompt", ""), "completion": obj.get("completion", "")})
        if bucket < 85:
            train_lines.append(clean_line)
        else:
            eval_lines.append(clean_line)

    train_path.write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    eval_path.write_text("\n".join(eval_lines) + "\n", encoding="utf-8")

    receipt = record_adaption_receipt(
        run_type="invent",
        purpose="Synthetic Adversarial Edge-Case & Question QA Suite",
        row_count=len(train_lines) + len(eval_lines),
        dataset_id=str(dataset_id),
        credits_used=est_credits,
        artifact_path=str(raw_path),
        extra={"train_rows": len(train_lines), "stress_eval_rows": len(eval_lines)},
    )
    return {
        "dataset_id": str(dataset_id),
        "train_jsonl": str(train_path),
        "stress_eval_jsonl": str(eval_path),
        "train_rows": len(train_lines),
        "eval_rows": len(eval_lines),
        "receipt": receipt,
    }

