"""Pillar 1: Adaption Adaptive Data grounding, augmentation & quality evaluation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from canopy.adaption_pipe.receipts import record_adaption_receipt
from canopy.config import ADAPTION_WORK_DIR, CONFIG, DATA_DIR, get_adaption_key


class ZeroLeakageViolationError(RuntimeError):
    """Raised if training/adaptation is attempted while CANOPY_EVAL_FROZEN is active."""


def _assert_not_frozen() -> None:
    if CONFIG.eval_frozen_mode:
        raise ZeroLeakageViolationError("CANOPY_EVAL_FROZEN=1 prevents training/adaptation on evaluation drops.")


def _wait_dataset_resilient(client: Any, dataset_id: str, timeout: int = 3600) -> None:
    """Poll Adaption dataset status with retry on transient SSL/network timeouts."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            st = client.datasets.get_status(dataset_id)
            status_val = str(getattr(st, "status", "") or "").lower()
            if status_val in ("completed", "succeeded", "done", "ready"):
                return
            if status_val in ("failed", "error", "cancelled"):
                raise RuntimeError(f"Adaption dataset {dataset_id} ended with status={status_val}")
        except RuntimeError:
            raise
        except Exception:
            pass
        time.sleep(15.0)
    raise TimeoutError(f"Timed out waiting for Adaption dataset {dataset_id}")


def run_adaptive_data_pipeline(
    seed_jsonl_path: Path,
    purpose: str = "Nilgiris Ecological Grounding & Taxonomic Optimization",
    max_rows: int = 300,
    domain_augment_rows: int = 700,
    general_augment_rows: int = 150,
    credit_budget_cap: float = 350.0,
    run_tag: str = "v1",
    resume_dataset_id: str | None = None,
) -> dict[str, Any]:
    """
    Upload seed ecological JSONL to Adaption (key_role='data'), run grounded Adaptive Data,
    fetch before/after evaluation scorecard, optionally augment toward >=1,000 rows,
    and download adapted parquet + augmented jsonl locally.
    """
    _assert_not_frozen()
    api_key = get_adaption_key("data")
    if not api_key:
        raise RuntimeError("Missing ADAPTION_KEY_DATA / ADAPTION_API_KEY in .env")

    from adaption import Adaption

    client = Adaption(api_key=api_key)
    actual_rows = sum(1 for l in seed_jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip())
    eff_max_rows = min(max_rows, actual_rows) if actual_rows > 0 else max_rows

    if resume_dataset_id:
        dataset_id = resume_dataset_id
    else:
        upload = client.datasets.upload_file(str(seed_jsonl_path))
        dataset_id = getattr(upload, "dataset_id", None) or getattr(upload, "id", None)

        # Wait briefly for upload indexing
        for _ in range(30):
            st = client.datasets.get_status(dataset_id)
            if getattr(st, "row_count", None) is not None:
                break
            time.sleep(2.0)

        client.datasets.run(
            dataset_id,
            column_mapping={"prompt": "prompt", "completion": "completion"},
            brand_controls={
                "hallucination_mitigation": True,
                "length": "detailed",
                "blueprint": (
                    "You are a Nilgiris & Western Ghats conservation biologist and bioacoustics specialist. "
                    "Preserve exact binomial nomenclature, elevation bounds (m), habitat zones, diel patterns, "
                    "acoustic frequency ranges (Hz), and IUCN status. Cite only verifiable ecological traits."
                ),
            },
            job_specification={
                "max_rows": eff_max_rows,
                "idempotency_key": f"canopy-adapt-{run_tag}",
            },
        )
    _wait_dataset_resilient(client, dataset_id, timeout=3600)

    # Fetch before/after evaluation metrics
    score_before = score_after = improvement_pct = percentile_after = None
    grade_before = grade_after = None
    for _ in range(24):
        try:
            ds = client.datasets.get(dataset_id)
            ev = getattr(ds, "evaluation_summary", None)
            if ev is None:
                ev_full = client.datasets.get_evaluation(dataset_id)
                ev = getattr(ev_full, "quality", None)
            if ev is not None and getattr(ev, "score_after", None) is not None:
                score_before = getattr(ev, "score_before", None)
                score_after = getattr(ev, "score_after", None)
                grade_before = getattr(ev, "grade_before", None)
                grade_after = getattr(ev, "grade_after", None)
                improvement_pct = getattr(ev, "improvement_percent", None)
                percentile_after = getattr(ev, "percentile_after", None)
                break
        except Exception:
            pass
        time.sleep(5.0)

    adapted_parquet = DATA_DIR / "species_ecology_adapted.parquet"
    dl_pq = client.datasets.download(dataset_id, file_format="parquet")
    if isinstance(dl_pq, (bytes, bytearray)):
        adapted_parquet.write_bytes(dl_pq)
    elif hasattr(dl_pq, "write_to_file"):
        dl_pq.write_to_file(str(adapted_parquet))
    else:
        import httpx

        resp = httpx.get(str(dl_pq), timeout=60.0)
        resp.raise_for_status()
        adapted_parquet.write_bytes(resp.content)

    receipt_main = record_adaption_receipt(
        run_type="adaptive_data",
        purpose=purpose,
        row_count=max_rows,
        dataset_id=str(dataset_id),
        score_before=score_before,
        score_after=score_after,
        grade_before=grade_before,
        grade_after=grade_after,
        improvement_percent=improvement_pct,
        percentile_after=percentile_after,
        artifact_path=str(adapted_parquet),
    )

    aug_artifact = ADAPTION_WORK_DIR / f"adapted_augmented_{run_tag}.jsonl"
    aug_dataset_id = None
    if domain_augment_rows > 0:
        est = client.datasets.augment(
            dataset_id=dataset_id,
            domain_rows=domain_augment_rows,
            general_rows=general_augment_rows,
            estimate=True,
        )
        est_credits = float(getattr(est, "estimated_credits_consumed", 0.0) or 0.0)
        if est_credits <= credit_budget_cap:
            aug_job = client.datasets.augment(
                dataset_id=dataset_id,
                domain_rows=domain_augment_rows,
                general_rows=general_augment_rows,
            )
            aug_dataset_id = getattr(aug_job, "dataset_id", None) or getattr(aug_job, "id", None)
            _wait_dataset_resilient(client, aug_dataset_id, timeout=3600)
            dl_aug = client.datasets.download(aug_dataset_id, file_format="jsonl")
            if isinstance(dl_aug, (bytes, bytearray)):
                aug_artifact.write_bytes(dl_aug)
            else:
                import httpx

                resp = httpx.get(str(dl_aug), timeout=60.0)
                resp.raise_for_status()
                aug_artifact.write_bytes(resp.content)

            record_adaption_receipt(
                run_type="augment",
                purpose=f"{purpose} (Domain Augmentation)",
                row_count=domain_augment_rows + general_augment_rows,
                dataset_id=str(aug_dataset_id),
                credits_used=est_credits,
                artifact_path=str(aug_artifact),
                extra={"source_dataset_id": str(dataset_id)},
            )

    return {
        "dataset_id": str(dataset_id),
        "augmented_dataset_id": str(aug_dataset_id) if aug_dataset_id else None,
        "adapted_parquet": str(adapted_parquet),
        "augmented_jsonl": str(aug_artifact) if aug_artifact.exists() else None,
        "receipt": receipt_main,
    }

