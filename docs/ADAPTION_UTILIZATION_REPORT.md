# Adaption AI Utilization & Evaluation Report

Every run below is backed by an immutable JSON receipt in `data/adaption_receipts/`.

| Run Type | Dataset / Model ID | Status | Rows | Metric / Config | Improvement | Notes |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| `adaptive_data` | `c7511bfe-5cef-454d-a3f9-e97f54885dc9` | `succeeded` | 50 | Quality `8.0 -> 8.7` | **+8.7%** | Downloaded to `data/species_ecology_adapted.parquet` (56,881 bytes). Raw ratio `(8.7-8.0)/8.0 = +8.75%`; API reports `+8.7%`. |
| `autoscientist` | `350d27fb-330e-4d12-8041-9833aadb19e6` | `succeeded` | 1,080 | Win Rate **`69.7%`** (`0.6974`, base: `google/gemma-3-4b-pt`) | — | Below `0.75` target win rate; checkpoint remains hosted on Adaption (not downloaded locally). |
| `invent` | `a48e64c5-ca77-4838-ba93-65855b4dbf2d` | `submitted (not downloaded)` | 300 | Requested synthesis job | — | Triggered via `--skip-invent-wait`; output artifact was **not** awaited, downloaded, or merged into the SFT corpus. |
| `stack_deploy` | `stack:canopy-ecoreasoner-eval` | `deployed` | — | `gemma-4-31b-it` (`tools=[]`, `agentic_memory=False`) | — | Optional online dossier reasoning endpoint; offline deterministic dossier fallback activates automatically when unreachable. |

## Transparency Disclosures
- **SFT Training Corpus Composition (`data/adaption_work/canopy_sft_upload.jsonl`, 1,080 rows):** `50` seed ecological catalog rows (`seed_ecology_core.jsonl`) + `1,030` deterministic `<TASK_MODE:>` template-generated rows from `build_sft_corpus()` (**0 rows** sourced from `invent`).
- **Credit Accounting:** Individual receipt JSONs record `credits_used: 0.0` because Adaption SDK job responses did not return per-job credit debit metadata; check the Adaption AI dashboard directly for account balance usage.
- **Offline Safety:** Core detection, open-set gating, HDBSCAN clustering, **The Ghost Population** HMM/MILP pipeline, and deterministic ecological dossiers all run 100% locally with zero live Adaption API dependency during judging.
- **Run Ordering:** `stack_deploy` (`2026-12-19T16:53:17Z`) was deployed prior to the refreshed `adaptive_data` receipt (`2026-12-20T01:33:56Z`) for dataset `c7511bfe-5cef-454d-a3f9-e97f54885dc9`.
