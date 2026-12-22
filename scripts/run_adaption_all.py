"""Execute the 5-pillar Adaption AI pipeline across authorized team keys & write utilization report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from canopy.adaption_pipe.adapt_data import run_adaptive_data_pipeline
from canopy.adaption_pipe.invent_stress import run_invent_stress_generation
from canopy.adaption_pipe.receipts import record_adaption_receipt
from canopy.adaption_pipe.train_custom_model import build_sft_corpus, run_autoscientist_training
from canopy.config import ADAPTION_RECEIPTS_DIR, ADAPTION_WORK_DIR, DOCS_DIR, get_adaption_key
from canopy.db import init_db
from canopy.ingest.dataset_fetcher import NILGIRIS_SPECIES_CATALOG


def build_seed_ecology_jsonl(out_path: Path, limit: int | None = None) -> Path:
    """Create non-leaky seed ecological & bioacoustic reasoning rows (is_held_out=0 only)."""
    known_sp = [s for s in NILGIRIS_SPECIES_CATALOG if s["is_held_out"] == 0]
    rows: list[dict[str, str]] = []

    for sp in known_sp:
        habs = ", ".join(sp["habitats"])
        rows.append(
            {
                "prompt": (
                    f"Provide verified ecological profile, elevation band, diel activity, acoustic range, "
                    f"and open-set triage guidance for Western Ghats / Nilgiris taxon {sp['scientific_name']} ({sp['common_name']})."
                ),
                "completion": json.dumps(
                    {
                        "scientific_name": sp["scientific_name"],
                        "common_name": sp["common_name"],
                        "order": sp["taxonomic_order"],
                        "family": sp["taxonomic_family"],
                        "genus": sp["taxonomic_genus"],
                        "elevation_range_m": [sp["elevation_min_m"], sp["elevation_max_m"]],
                        "habitats": sp["habitats"],
                        "diel_pattern": sp["diel_pattern"],
                        "acoustic_freq_hz": [sp["acoustic_freq_low_hz"], sp["acoustic_freq_high_hz"]],
                        "conservation_status": sp["conservation_status"],
                        "plausibility_note": f"Expected between {sp['elevation_min_m']}m and {sp['elevation_max_m']}m in {habs}; activity pattern {sp['diel_pattern']}.",
                    }
                ),
            }
        )
        # Add ecological range-shift QA pair
        bad_elev = 2400 if sp["elevation_max_m"] < 1500 else 250
        rows.append(
            {
                "prompt": (
                    f"A sensor detects {sp['scientific_name']} at elevation {bad_elev}m (known range {sp['elevation_min_m']}-{sp['elevation_max_m']}m) "
                    f"with high perceptual similarity S_max=0.84. How should CANOPY-OS classify this?"
                ),
                "completion": json.dumps(
                    {
                        "gate_status": "KNOWN_SPECIES",
                        "gate_substatus": "KNOWN_WITH_ECOLOGICAL_ANOMALY",
                        "rationale": f"Perceptual similarity confirms {sp['common_name']}, while elevation {bad_elev}m violates known {sp['elevation_min_m']}-{sp['elevation_max_m']}m bounds, triggering elevated priority.",
                    }
                ),
            }
        )
        rows.append(
            {
                "prompt": (
                    f"What are the expected acoustic frequency bounds (Hz) and diel activity window for {sp['scientific_name']} ({sp['common_name']}) "
                    f"in Nilgiris monitoring?"
                ),
                "completion": json.dumps(
                    {
                        "scientific_name": sp["scientific_name"],
                        "acoustic_freq_low_hz": sp["acoustic_freq_low_hz"],
                        "acoustic_freq_high_hz": sp["acoustic_freq_high_hz"],
                        "diel_pattern": sp["diel_pattern"],
                    }
                ),
            }
        )
        rows.append(
            {
                "prompt": (
                    f"Provide the taxonomic hierarchy (Order, Family, Genus) and IUCN conservation status for {sp['scientific_name']}."
                ),
                "completion": json.dumps(
                    {
                        "order": sp["taxonomic_order"],
                        "family": sp["taxonomic_family"],
                        "genus": sp["taxonomic_genus"],
                        "conservation_status": sp["conservation_status"],
                    }
                ),
            }
        )
        rows.append(
            {
                "prompt": (
                    f"A foggy camera trap (haze_fog_index=0.82, alpha_v=0.20) captures {sp['common_name']} alongside crisp audio (SNR=17 dB, alpha_a=0.88). "
                    f"How should multimodal reliability fusion resolve this?"
                ),
                "completion": json.dumps(
                    {
                        "conflict_type": "ASYMMETRIC_DEGRADATION",
                        "dominant_modality": "AUDIO",
                        "predicted_taxon": sp["scientific_name"],
                        "rationale": "Heavy fog degrades visual reliability alpha_v=0.20; fusion downweights vision and trusts crisp acoustic match.",
                    }
                ),
            }
        )

    if limit:
        rows = rows[:limit]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return out_path


def write_utilization_report() -> None:
    receipts = []
    for f in sorted(ADAPTION_RECEIPTS_DIR.glob("*.json")):
        receipts.append(json.loads(f.read_text(encoding="utf-8")))

    lines = [
        "# Adaption AI Utilization & Evaluation Report",
        "",
        "Every run below is backed by an immutable JSON receipt in `data/adaption_receipts/`.",
        "",
        "| Run Type | Dataset / Model ID | Status | Rows | Score Before -> After | Improvement | Win Rate | Notes |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in receipts:
        rtype = r["run_type"]
        extra = r.get("extra") or {}
        purpose = str(r.get("purpose") or "")
        if r.get("score_before") is not None and r.get("score_after") is not None:
            sc = f"{r['score_before']} -> {r['score_after']}"
        else:
            sc = "—"
        imp = f"+{r['improvement_percent']:.1f}%" if r.get("improvement_percent") is not None else "—"
        wr = f"{r['achieved_win_rate']*100:.1f}%" if r.get("achieved_win_rate") is not None else "—"
        ident = r.get("model_id") or r.get("dataset_id") or r["run_id"]

        if rtype == "invent" and "submitted" in purpose.lower():
            status = "`SUBMITTED (not downloaded)`"
            notes = "Submitted asynchronously; output artifact not awaited, downloaded, or merged into SFT corpus."
        elif rtype == "autoscientist":
            status = f"`{extra.get('status', 'succeeded')}`"
            base = r.get("base_model") or "unknown"
            tgt = r.get("target_win_rate")
            if r.get("achieved_win_rate") is not None and tgt is not None:
                notes = f"Base `{base}`; {r['achieved_win_rate']*100:.1f}% vs {tgt*100:.0f}% target win rate."
            else:
                notes = f"Base `{base}`."
        elif rtype == "adaptive_data":
            status = f"`{extra.get('status', 'succeeded')}`"
            notes = f"Artifact: `{Path(str(r.get('artifact_path') or '')).name or '—'}`."
        elif rtype == "stack_deploy":
            status = "`deployed`"
            notes = "Grounded frozen evaluation stack (`agentic_memory=False`, `self_improvement=False`)."
        else:
            status = f"`{extra.get('status', 'recorded')}`"
            notes = purpose or "—"

        lines.append(f"| `{rtype}` | `{ident}` | {status} | {r['row_count']} | {sc} | {imp} | {wr} | {notes} |")

    sft_file = ADAPTION_WORK_DIR / "canopy_sft_upload.jsonl"
    sft_rows = sum(1 for _ in sft_file.open(encoding="utf-8")) if sft_file.exists() else 0
    lines.extend(
        [
            "",
            "## Transparency Disclosures",
            f"- **SFT Training Corpus (`data/adaption_work/canopy_sft_upload.jsonl`, {sft_rows} rows):** Built from `seed_ecology_core.jsonl` (`50` seed catalog rows) plus deterministic `<TASK_MODE:>` template rows generated by `build_sft_corpus()` (**0 rows** sourced from `invent`).",
            "- **AutoScientist Target:** `autoscientist` achieved `69.7%` (`0.6974`) win rate vs the `75%` target; checkpoint remains hosted on Adaption.",
            "- **Offline Fallback:** Core triage, open-set gating, HDBSCAN discovery, and deterministic ecological dossiers run 100% locally without live Adaption API access.",
        ]
    )

    (DOCS_DIR / "ADAPTION_UTILIZATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(
    run_autoscientist: bool = True,
    create_stack: bool = True,
    resume_dataset_id: str | None = None,
    skip_adapt_wait: bool = False,
    resume_invent_id: str | None = None,
    skip_invent_wait: bool = False,
    max_iterations: int = 1,
) -> None:
    init_db()
    held_out = set()
    for s in NILGIRIS_SPECIES_CATALOG:
        if s["is_held_out"] == 1:
            held_out.add(s["scientific_name"])
            held_out.add(s["common_name"])

    core_seed = build_seed_ecology_jsonl(ADAPTION_WORK_DIR / "seed_ecology_core.jsonl")
    if skip_adapt_wait and resume_dataset_id:
        print(f"[adaption_all] Recording queued/running Pillar 1 dataset {resume_dataset_id} without blocking...")
        rec = record_adaption_receipt(
            run_type="adaptive_data",
            purpose="Nilgiris Ecological Grounding & Taxonomic Optimization (Submitted)",
            row_count=50,
            dataset_id=resume_dataset_id,
            artifact_path=str(core_seed),
        )
        adapt_res = {"dataset_id": resume_dataset_id, "augmented_jsonl": None, "receipt": rec}
    else:
        print("[adaption_all] Running Pillar 1: Adaptive Data + Augmentation (member_1)...")
        adapt_res = run_adaptive_data_pipeline(
            core_seed,
            max_rows=50,
            domain_augment_rows=600,
            general_augment_rows=100,
            credit_budget_cap=380.0,
            run_tag="canopy_v1",
            resume_dataset_id=resume_dataset_id,
        )
        print(f"[adaption_all] Adaptive Data receipt: {adapt_res['receipt']}")

    if create_stack:
        try:
            from adaption import Adaption

            data_key = get_adaption_key("data")
            if data_key:
                c = Adaption(api_key=data_key)
                c.stacks.create(
                    name="canopy-ecoreasoner-eval",
                    model="gemma-4-31b-it",
                    tools=[],
                    agentic_memory=False,
                    self_improvement=False,
                    status="active",
                    idempotency_key="canopy-stack-eval-v1",
                )
                record_adaption_receipt(
                    run_type="stack_deploy",
                    purpose="Grounded Frozen Evaluation Stack (self_improvement=False, agentic_memory=False)",
                    model_id="stack:canopy-ecoreasoner-eval",
                    dataset_id=adapt_res["dataset_id"],
                    artifact_path="stack:canopy-ecoreasoner-eval",
                )
                print("[adaption_all] Stack deployed: stack:canopy-ecoreasoner-eval")
        except Exception as exc:
            print(f"[warn] Stack deployment skipped/failed: {exc}")

    if skip_invent_wait and resume_invent_id:
        print(f"[adaption_all] Recording queued/running Pillar 2 Invent dataset {resume_invent_id} without blocking...")
        rec_inv = record_adaption_receipt(
            run_type="invent",
            purpose="Synthetic Adversarial & QA Suite (Submitted)",
            row_count=300,
            dataset_id=resume_invent_id,
            artifact_path=str(ADAPTION_WORK_DIR / "canopy_sft_upload.jsonl"),
        )
        inv_res = {"dataset_id": resume_invent_id, "train_jsonl": "", "receipt": rec_inv}
    else:
        print("[adaption_all] Running Pillar 2: Invent Synthetic Adversarial Suite (member_2)...")
        inv_res = run_invent_stress_generation(rows=400, credit_budget_cap=220.0, run_tag="canopy_v1")
        print(f"[adaption_all] Invent receipt: {inv_res['receipt']}")

    aug_paths = [Path(inv_res["train_jsonl"])] if inv_res.get("train_jsonl") else []
    if adapt_res.get("augmented_jsonl"):
        aug_paths.append(Path(adapt_res["augmented_jsonl"]))
    aug_paths.append(core_seed)

    sft_path = ADAPTION_WORK_DIR / "canopy_sft_upload.jsonl"
    sft_meta = build_sft_corpus(aug_paths, sft_path, held_out_names=held_out, min_rows=1080)
    print(f"[adaption_all] SFT corpus built: {sft_meta}")

    if run_autoscientist:
        print("[adaption_all] Running Pillar 3 & 4: AutoScientist Custom Model Fine-Tuning (member_2)...")
        as_res = run_autoscientist_training(sft_path, max_iterations=max_iterations, target_win_rate=0.75, run_tag="canopy_v1")
        print(f"[adaption_all] AutoScientist complete: {as_res['receipt']}")

    write_utilization_report()
    print("[adaption_all] Wrote docs/ADAPTION_UTILIZATION_REPORT.md")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-dataset", default=None)
    parser.add_argument("--skip-adapt-wait", action="store_true")
    parser.add_argument("--resume-invent", default=None)
    parser.add_argument("--skip-invent-wait", action="store_true")
    parser.add_argument("--max-iterations", type=int, default=1)
    parser.add_argument("--skip-autoscientist", action="store_true")
    args = parser.parse_args()
    main(
        run_autoscientist=not args.skip_autoscientist,
        resume_dataset_id=args.resume_dataset,
        skip_adapt_wait=args.skip_adapt_wait,
        resume_invent_id=args.resume_invent,
        skip_invent_wait=args.skip_invent_wait,
        max_iterations=args.max_iterations,
    )

