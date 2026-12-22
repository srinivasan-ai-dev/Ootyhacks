# CANOPY-OS — Beyond the Canopy & The Ghost Population

**OOTY HACKS 2026 | Mission 02: Multimodal AI for Biodiversity Discovery & Unknown Species Recognition (+ 12th-Hour Bonus Mission)**

**CANOPY-OS** is an offline-first, CPU-optimized multimodal biodiversity discovery and sampling-bias correction platform built to replace brittle closed-set wildlife classifiers and misleading ecological monitoring trends. It runs **100% locally offline** on CPU using real pretrained foundation models, exact Bayesian dynamic occupancy inference, exact 0-1 integer optimization, and verified **Adaption AI** pipelines.

---

## Key Capabilities & Verified Results

### 1. Core Mission 02 — *Beyond the Canopy* (`canopy/`)
- **Data Cleaning & Integration (`canopy/ingest/`):** CSV/JSON/JSONL/Parquet + folder drop adapter, missing-value imputation with `imputed_fields` audit flags, `SHA-256` + perceptual `dHash` burst dedup + `MFCC` near-dup collapse, and taxonomic synonym normalization.
- **Dual-Rate Bioacoustic DSP (`canopy/audio/`):** `<=44.1 kHz` DSP + `16 kHz` **YAMNet ONNX** + `48 kHz` **BirdNET V2.4 ONNX**, Log-Mel & **PCEN** spectrograms, active-frame SNR, **NDSI**, duration-normalized **ACI**, `HPSS` cicada/harmonic ratio, and 3-band (`LOW`/`MID`/`HIGH`) overlapping call isolation.
- **Camera-Trap Quality & Per-ROI Vision (`canopy/vision/`):** Nocturnal-safe block Laplacian sharpness, Night-IR-safe Dark-Channel haze detection, non-destructive **LAB-space CLAHE** dehaze slider, multi-animal **YOLOv8n ONNX** ROI detection (saliency fallback), and **BioCLIP (`imageomics/bioclip`)** embeddings.
- **Conformalized 4-Way Open-Set Gate (`canopy/fusion/`):** Dynamic modality reliability weighting ($\alpha_a, \alpha_v$), JSD "Evidence Tug-of-War" conflict resolution (including `ASYMMETRIC_DEGRADATION` and `CLEAN_CO_OCCURRENCE`), Mac Aodha soft ecological prior, Split Conformal + Relative Mahalanobis gating (`KNOWN_SPECIES`, `UNFAMILIAR_BIOLOGICAL`, `NOISE_ARTEFACT`, `AMBIGUOUS`), and **Hierarchical Taxonomic Backoff** (13 Tree-of-Life vision anchors + 3 acoustic guild anchors).
- **Unsupervised Discovery & Triage (`canopy/discovery/`):** CPU InfoNCE residual SSL adapter with Silhouette guard, `PCA-32 -> HDBSCAN` clustering, `UMAP-2D` constellation, 4-check artefact filtering, `±30 min` cross-modal linking, and live interactive `0–100` Priority Weight sliders.
- **Verified Non-Leaky Metrics ([BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md), `EVAL-20261220013540-1d1409`):**
  - Automated Leakage Audit: **`Passed: True`** (`11` known species, `4` held-out unseen species, `0` overlaps/collisions/SFT leaks)
  - Audio-Only Macro-F1: **`1.0000`** | Image-Only Zero-Shot Macro-F1: **`0.4444`** | Known Macro-F1 / Top-1: **`0.5833` / `0.5833`**
  - Open-Set Unknown AUROC: **`0.8452`** | Noise & Artefact Rejection: **`1.0000`**
  - HDBSCAN Unseen Cluster NMI: **`0.5501`** | Cluster Silhouette Score: **`0.4729`** (`4` biological candidate clusters)

### 2. 12th-Hour Bonus Mission — *The Ghost Population* (`canopy/ghost/`)
- **Forensic Multi-Source Cleaning (`cleaner.py`):** Cleaned all 6 supplementary CSVs offline — rescued **591** would-be orphan joins from `survey_id` casing mismatches, deduplicated `1,153` rows, neutralized **`462` dead zero-effort sensors** (`active_minutes = 0`), fixed `260` `%`-formatted scores, `211` string booleans, `135` negative counts, and `126` out-of-range covariates (`[-0.25, 1.27]` clamped to `[0, 1]`).
- **Root-Cause Sampling-Bias Discovery:** Firmware `F2` surged false positives by **`2.30x`** (`3.84% -> 8.85%`). Because `SOUTH` switched `100%` to `F2` in `W2–W3`, naive monitoring reported a **`+11.5 pp`** increase when true occupancy actually **fell `-4.2 pp`** (`FALSE_INCREASE_MIRAGE`), while masking **`SP07`'s `-19.7 pp` crash** (naive `-3.3 pp`).
- **Exact 16-State Dynamic Royle-Link HMM (`occupancy.py`):** Trained strictly on `60 CAL` sites with zero `BLIND` leakage (`5`-fold site-grouped CV):

| Model | Brier ↓ | Log-Loss ↓ | ROC-AUC ↑ | Local-Loss AUC ↑ | Species-Wave MAE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Ever-Detected (`max(y)`) | `0.2562` | `2.9502` | `0.7448` | `0.6605` | `0.1913` |
| Static Royle-Link (no prior) | `0.0973` | `0.3121` | `0.9354` | `0.9044` | `0.0715` |
| Static Royle-Link + Habitat | `0.0874` | `0.2812` | `0.9497` | `0.9219` | `0.0231` |
| **Dynamic Royle-Link HMM (CANOPY-OS)** | **`0.0636`** | **`0.2062`** | **`0.9741`** | **`0.9534`** | **`0.0183`** |

- **Exact Budgeted Site Optimizer (`optimizer.py`, `scipy.optimize.milp`):** Selects **`21` `BLIND` sites** (`CENTRAL: 5`, `NORTH: 9`, `SOUTH: 7`, all `>= 2` per region) using **`30 / 30`** resource units — **`+111.70%`** higher Value-of-Information than feasible random selection.

### 3. Adaption AI Integration ([ADAPTION_UTILIZATION_REPORT.md](docs/ADAPTION_UTILIZATION_REPORT.md))
Backed by immutable receipts in `data/adaption_receipts/`:
- **Adaptive Data (`c7511bfe-5cef-454d-a3f9-e97f54885dc9`):** Quality score **`8.0 → 8.7` (`+8.7%`)** — downloaded locally to `data/species_ecology_adapted.parquet`.
- **AutoScientist (`350d27fb-330e-4d12-8041-9833aadb19e6`):** Custom fine-tuned `google/gemma-3-4b-pt` across `1,080` leak-free rows (**`69.7%`** best win rate).
- **Frozen Evaluation Stack (`stack:canopy-ecoreasoner-eval`)** + **Invent Synthetic Suite (`a48e64c5-ca77-4838-ba93-65855b4dbf2d`)**.

---

## Quickstart (Integrated UI + API, Offline-Ready)
```powershell
# 1. Install Python dependencies & warm local foundation models
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.warm_models

# 2. Build React/Vite frontend (served directly by FastAPI at "/")
Set-Location frontend; npm install; npm run build; Set-Location ..

# 3. Seed demo observations & run offline tests (17/17 passing)
.\.venv\Scripts\python.exe -m scripts.seed_demo --skip-fetch
.\.venv\Scripts\python.exe -m pytest -v

# 4. Launch integrated CANOPY-OS dashboard at http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m uvicorn canopy.api.main:app --host 127.0.0.1 --port 8000
```

## Documentation & Reports
- [PS2_1.pdf](docs/PS2_1.pdf) — Official Mission 02 Brief
- [PS2_THE_GHOST_POPULATION_Participant_Mission.pdf](docs/PS2_THE_GHOST_POPULATION_Participant_Mission.pdf) — 12th-Hour Bonus Mission Brief
- [GHOST_POPULATION_REPORT.md](docs/GHOST_POPULATION_REPORT.md) — Full Bonus Mission Analysis, CV Ablation & 30-Unit MILP Plan
- [PRD.md](docs/PRD.md) — Complete Architecture & Requirements Specification
- [DATASET_CARD.md](docs/DATASET_CARD.md) — Public Dataset Sources, Splits & Licenses
- [BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) — Live Non-Leaky Evaluation & Leakage Audit
- [ADAPTION_UTILIZATION_REPORT.md](docs/ADAPTION_UTILIZATION_REPORT.md) — Adaption AI Receipts
- [REFERENCES_AND_RESEARCH.md](docs/REFERENCES_AND_RESEARCH.md) — Peer-Reviewed Literature
- [DEMO_RUNBOOK_AND_CHECKLIST.md](docs/DEMO_RUNBOOK_AND_CHECKLIST.md) — Live Demo Script & Offline Checklist

## Honest Limitations & Disclosures
- Zero-shot `Image-Only Macro-F1` (`0.4444` on `12` real field samples) uses frozen BioCLIP text prompts without fine-tuning on evaluation imagery; species-specific few-shot visual prototypes improve accuracy further without changing the open-set gate.
- Synthetic stress fixtures (`source_split=stress`) are strictly labeled and isolated from clean field metrics.
- No secrets or `.env` files are included in this repository (see `.env.example`).
