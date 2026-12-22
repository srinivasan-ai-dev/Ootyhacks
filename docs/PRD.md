# Product Requirements Document (PRD): **CANOPY-OS**
**Project:** CANOPY-OS — Taxonomic-Backoff Multimodal Biodiversity Discovery & Ecological Intelligence Platform  
**Event:** OOTY HACKS 2026 — The Summit Expedition (`Mission 02 — Beyond the Canopy`)  
**Source Specification:** [PS2_1.pdf](file:///D:/Ootyhacks/Ootyhacks/docs/PS2_1.pdf)  
**Version:** 3.0 (6-Agent Audited SOTA + Verified Live Endpoints — Locked Guaranteed-Winner Blueprint)  
**Status:** Ready for Implementation  

---

## 1. Executive Vision & Product Thesis

### 1.1 Real-World Problem
Passive Acoustic Monitoring (PAM) sensors and camera traps in complex montane ecosystems (Nilgiris / Western Ghats) generate noisy, incomplete, multi-source wildlife observations. Conventional closed-set tools (BirdNET, MegaDetector, Arbimon) are siloed and fail because they:
1. Force-label unfamiliar/undocumented species into predefined classes.
2. Misclassify wind, rain, insects, electrical hums, chainsaws, or swaying foliage as wildlife.
3. Degrade or crash when one modality is absent, blurred, fog-occluded, or when multiple species vocalize/appear simultaneously.
4. Offer zero workflow to group recurring unknown signals or prioritize unusual discoveries for field scientists.

### 1.2 Product Definition
**CANOPY-OS** is an offline-first, CPU-optimized multimodal ecological intelligence platform that ingests audio recordings, camera-trap images, pre-extracted acoustic features, environmental noise baselines, ecological metadata, **and structured question/mission tasks** to:
1. Clean, impute, deduplicate, and join heterogeneous multimodal records.
2. Separate biological signals from environmental noise (via Log-Mel + **PCEN** + bioacoustic indices) and decompose overlapping calls + multi-animal frames.
3. Fuse acoustic, visual, and ecological plausibility evidence with dynamic degradation weighting and **"Evidence Tug-of-War"** conflict preservation.
4. Classify every observation via a **calibrated 4-Way Open-Set Gate** (`KNOWN_SPECIES`, `UNFAMILIAR_BIOLOGICAL`, `NOISE_ARTEFACT`, `AMBIGUOUS`) paired with **Hierarchical Taxonomic Backoff** (`Species -> Genus -> Family -> Order`, or `"No close taxonomic relative above threshold"`).
5. Adapt foundation embeddings via **CPU InfoNCE Self-Supervised Domain Adaptation** and discover recurring unknown clusters via **UMAP + HDBSCAN** ("Uncharted Islands" constellation with biological-vs-artefact filtering and cross-modal site/time linking).
6. Rank discoveries by **Scientific Investigation Priority (0–100)** with **interactive judge/ecologist weight sliders**, inspectable evidence, and **CANOPY-EcoReasoner** scientific dossiers (fine-tuned via Adaption `AutoScientist`, with deterministic offline fallback).

---

## 2. Target Environment, Runtime Guards & Integrity Rules

### 2.1 Verified Host & Python 3.12 CPU-Safe Stack
- **Host:** Windows 11 (`AMD64`), 8 logical CPU cores, **no CUDA/NVIDIA GPU**.
- **Runtimes:** Isolated Python `3.12.10` `.venv`, Node.js `v24.21.0`, npm `11.19.0`, local **SQLite WAL** (`data/canopy.db`).
- **Startup Thread Contention Guard:** Pin `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`, `NUMBA_NUM_THREADS=4` before heavy imports; configure `torch.set_num_threads(4)` and `onnxruntime` `intra_op_num_threads=4, inter_op_num_threads=1`.
- **Verified Packages & Fallbacks:**
  - Core compute: `numpy>=2.0.0,<2.3.0` (or pinned `numpy>=1.26.4,<2.0.0` if any ABI clash arises), `scipy>=1.14.0`, `torch>=2.4.0` + `torchvision>=0.19.0` (CPU index), `open_clip_torch>=2.26.1` (`BioCLIP`), `onnxruntime>=1.19.0` (`YAMNet`), `opencv-python-headless>=4.10.0.84` (prevents Qt/HighGUI thread crashes in FastAPI), `librosa>=0.10.2.post1` (`PCEN` + Log-Mel), `soundfile>=0.12.1`, `av>=12.0.0` (self-contained FFmpeg fallback for `.mp3/.ogg`), `scikit-learn>=1.5.0`, `umap-learn>=0.5.7` (PCA fallback if $N<15$), `hdbscan>=0.8.40` (fallback `sklearn.cluster.HDBSCAN` -> `DBSCAN`), `ImageHash>=4.3.1`, `pandas>=2.2.2`, `pyarrow>=17.0.0`, `fastapi>=0.115.0`, `uvicorn>=0.30.0`, `adaption`.
  - Keep `birdnet` strictly optional (no broken TFLite `win_amd64` Py3.12 hard dependency).

### 2.2 Competition Integrity, Zero-Leakage & Extensibility Rules
1. **Honesty & Provenance:** Never fabricate species labels, benchmark scores, row counts, or citations. Tag every record by `source_split` (`field`, `portal`, `stress`, `unlabelled`, `midnight_drop`) and keep synthetic stress mixes isolated from real-field metrics.
2. **Zero-Leakage Evaluation Lock (`CANOPY_EVAL_FROZEN=1`):** The 12:00 AM evaluation dataset/questions **cannot be used to train, tune, or refine model parameters**. During evaluation drop execution (`scripts/evaluate_drop.py` / `POST /api/evaluate_drop`), model weights, thresholds, scalers, and `AutoScientist` adapters stay strictly frozen (checksum-verified).
3. **Midnight Extra Mission Extensibility:** Nothing stops building or integrating **new features/plugins** after 12:00 AM! Decoupled `MissionPanelSlot.tsx`, `canopy/api/mission_routes.py`, `/api/admin/register_prototype`, and our **35% reserved Adaption credits** let us absorb any new midnight mission task in <30 minutes without breaking core pipelines.

---

## 3. Complete Technical Specifications (`PS2_1.pdf` Sections 4A–4F)

### 3.1 Section 4A — Data Preprocessing & Integration (`canopy/ingest/`)
- **Multi-Format Media & Tabular Ingestion:**
  - **Audio (`.wav/.mp3/.flac/.ogg`):** Decode chain `soundfile` -> `av` (PyAV) -> `librosa`. Dual stream: `sr_dsp = min(sr_orig, 44100)` for full-bandwidth DSP/PCEN/NDSI/slicing, and `16 kHz` mono `float32` via `resample_poly` for YAMNet ONNX.
  - **Images (`.jpg/.png/.webp`):** Extract EXIF timestamp/GPS (`Pillow`), normalize grayscale/RGBA to RGB.
  - **Tabular (`.csv/.json/.jsonl/.parquet`) & Acoustic Feature Vectors:** `SchemaAdapter` normalizes arbitrary column aliases (`site_id`, `elevation_m`, `habitat`, `captured_at`, `lat`, `lon`, `species_raw`, `audio_path`, `image_path`, `mfcc_*`, `f_min`, `f_max`, `centroid`, `duration_s`, `snr_db`, `ndsi`, `aci`).
- **Cleaning & Deduplication (`cleaner.py`):**
  - Missing values imputed from `site_baselines` or site centroids; every imputed column recorded explicitly in `imputed_fields_json`.
  - Exact dedup via `SHA-256`; camera burst dedup via perceptual `dHash` (`Hamming <= 4` within `10s` at same `site_id` grouped into `seq_id`); near-duplicate audio flagged via normalized MFCC cosine `>= 0.985`.
  - Taxonomic synonym canonicalization (e.g., `Hemitragus hylocrius` -> `Nilgiritragus hylocrius` / `Nilgiri Tahr`) + conflicting annotation flagging (`label_conflict_flag=1`).

### 3.2 Section 4B — Acoustic & Visual Species Recognition (`canopy/audio/`, `canopy/vision/`)
- **Acoustic Conditioning, PCEN, Cicada Separation & Bioacoustic Indices (`dsp.py`):**
  - Zero-phase 4th-order Butterworth SOS bandpass `[80 Hz, min(16000 Hz, 0.45 * sr_dsp)]` (`sosfiltfilt`) + DC removal + empty/silent clip guard (`max|x| < 1e-9` -> `NOISE_ARTEFACT`).
  - **Dual Spectrogram Views:** Render both **Log-Mel** (`AmplitudeToDB`) and **PCEN** (`librosa.pcen`, Per-Channel Energy Normalization suppressing steady rain/wind/cicada drone).
  - **Nilgiris Cicada/Insect Filter (`HPSS` + Crest Factor):** Use `librosa.effects.hpss` + temporal modulation crest factor so stationary cicada/cricket choruses in `[2–11 kHz]` don't inflate NDSI or mask modulated bird/frog calls.
  - **Zero-Pad-Safe Noise Floor & Oversubtracted Spectral Floor:** Exclude near-silent padded frames ($\sum_f P(f,t) < 10^{-12}$); estimate noise floor $\hat{N}(f)$ from lowest 15% frames; compute $\hat{P}_{\text{clean}} = \max(P - 1.2\hat{N},\; 0.05 P)$; compute **Active-Frame $\text{SNR}_{\text{active}}$** over frames exceeding $2\hat{N}$.
  - **NDSI & Duration-Normalized $\text{ACI}_{\text{norm}}$:** Welch PSD over $B_{\text{bio}} = [2000, \min(11000, 0.45\,\text{sr}_{\text{dsp}})]\text{ Hz}$ vs $B_{\text{anth}} = [200, 1500]\text{ Hz}$; mean per-bin normalized ACI over `1.0s` clumped sub-windows ($\in [0, 2]$) + Shannon entropy $H_f$ + Tonality.
- **Overlapping Call Segmentation + BirdCLEF Temporal Smoothing (`event_segmenter.py`):**
  - Sliding `3.0s` windows (`1.0s` hop) across 3 bands: `LOW [150, 1500 Hz]`, `MID [1500, 5500 Hz]`, `HIGH [5500, min(12000, 0.45*sr_dsp) Hz]` (clamped dynamically to Nyquist). Apply BirdCLEF `[0.1, 0.2, 0.4, 0.2, 0.1]` temporal window smoothing + hysteresis thresholding ($\theta_{\text{on}} = 4\hat{N}_b$, $\theta_{\text{off}} = 2\hat{N}_b$). Simultaneous active bands (`overlap > 0.10s`) emit distinct bandpass-isolated `sub_events`.
- **Dual CPU Acoustic ONNX Backbones (`embedder.py`):**
  - **`justinchuby/BirdNET-onnx` (BirdNET V2.4, ~52 MB ONNX, `48 kHz` `3.0s` = `144,000` samples):** Natively outputs `6,522` species logits + `1024-d` bioacoustic embeddings on Windows Python 3.12 CPU (`onnxruntime`).
  - **`YAMNet ONNX` (`audiomagic/yamnet-onnx`, ~15 MB, `16 kHz`):** Dynamically probes `session.get_inputs()[0].shape`, maps `521` AudioSet classes (`Bio` vs `Wind/Rain/Noise` vs Threats `Chainsaw/Vehicle/Engine/Gunshot`), and applies **training-mean centering** before L2 normalization ($\mathbf{z}_a = \text{L2}(\mathbf{e}_a - \bar{\mu}_a)$) to eliminate ReLU positive-orthant cosine inflation.
- **Visual Quality Diagnostics & Mothbot Per-ROI BioCLIP (`quality.py`, `detector.py`, `embedder.py`):**
  - Resize working copy to max edge `640px`.
  - **Nocturnal-Safe Sharpness:** Top-25% $8\times 8$ block Laplacian variance (`0.7`) + global variance (`0.3`) mapped via $1 - \exp(-v / 180)$.
  - **Night-IR-Safe Dark-Channel Haze Index:** $15\times 15$ dark channel with atmospheric light clamped $A \ge 0.50$, combined with contrast gated by $\mu_Y > 0.25$ so dark night frames aren't mislabeled as fog.
  - **LAB-Space CLAHE & Dark-Channel Dehazing Preview:** Applied strictly to the **$L$ channel** in CIELAB space (preserving true plumage/pelage hue) as a non-destructive XAI preview.
  - **Multi-Animal Mothbot Isolation + BioCLIP (`imageomics/bioclip`, 599 MB ViT-B/16):** `Kalray/yolov8n.onnx` / `flotek/mdv6-yolov9c-int8.onnx` (fallback OpenCV saliency), max `K=6` wildlife ROIs padded 12%, humans/vehicles tagged `THREAT_HUMAN`. Classify **each ROI independently** (apply `w_full <= 0.15` context only when $K=1$, zero multi-animal vector smearing). Optional Tier-2 **`bioclip-2` (`ViT-L/14`, variable-dim BLOB)** escalation for top-priority `UNFAMILIAR`/`AMBIGUOUS` samples. Blank/foliage frames ($K=0$, saliency `<0.20`) route to `NOISE_ARTEFACT`.

### 3.3 Section 4C, 4E, 4F — Conformalized Multimodal Fusion, 4-Way Open-Set Gate & Priority (`canopy/fusion/`, `canopy/discovery/priority.py`)
- **NLL-Calibrated Modality Probabilities & NegLabel Proxy Scoring:** Calibrate per-modality temperatures $T_a, T_v$ via negative log-likelihood on `known_val`. Compute **MCM temperature-scaled scores**, **Free Energy** $-E(x)$, **NegLabel Proxy Rejection** ($M$ zero-cost BioCLIP negative/artefact/non-Nilgiris prompts $\mathcal{Y}^-$), and **Relative Mahalanobis Distance** ($\text{RMD}_k(z) = M_k(z) - M_0(z)$ with `LedoitWolf` shrinkage).
- **Dynamic Reliability Weights & Missing-Modality Resilience:**
  $$\alpha_a = \mathbb{I}[\text{audio}] \cdot \sigma\big(0.25(\text{SNR}_{\text{active}} - 6.0) + 1.8\,\text{NDSI} + 2.5(P_{\text{bio}} - 0.35)\big)$$
  $$\alpha_v = \mathbb{I}[\text{image}] \cdot \sigma\big(3.0(\text{sharpness} - 0.35) - 3.2(\text{haze\_fog} - 0.30) + 2.5(\text{roi\_conf} - 0.35) + 1.5(\text{exposure} - 0.50)\big)$$
  Missing modality sets $\alpha_m = 0$ cleanly (`phi_cov = 1.0` bimodal, `0.92 + 0.08 * max_s` unimodal).
- **Conflict Resolution ("Evidence Tug-of-War"):** Compare temperature-calibrated $\tilde{p}_a, \tilde{p}_v$ via base-2 $\text{JSD}(\tilde{p}_a \| \tilde{p}_v)$ when $\alpha_a, \alpha_v > 0.25$:
  - *Asymmetric degradation* ($\text{JSD} > 0.45$, $|\alpha_a - \alpha_v| > 0.30$): downweight degraded modality (`* 0.15`) and log `ASYMMETRIC_DEGRADATION`.
  - *Clean co-occurrence* ($\alpha_a, \alpha_v > 0.60$, disagreeing top-1, $\text{JSD} > 0.40$): **never average** — flag `CLEAN_CO_OCCURRENCE` and report both taxa.
- **Mac Aodha Damped Bayesian Ecological Prior $P_e(s \mid \mathbf{m})$:** Soft log-prior adjustment $\ell_{\text{post}}(s) = \ell_{\text{fusion}}(s) + \lambda \log(\epsilon + (1-\epsilon)P_e(s \mid \mathbf{m}))$ (never a hard override) plus independent anomaly detector ($P_e < \tau_{\text{eco}} = 0.30 \implies$ `KNOWN_WITH_ECOLOGICAL_ANOMALY`). When all metadata fields are missing, skip prior cleanly and set `metadata_skipped=True` so UI displays *"Metadata unavailable — plausibility check skipped"*.
- **Split Conformal Prediction + 4-Way Open-Set Gate (`alpha=0.05` calibrated on `known_val`):**
  Compute finite-sample conformal set $C(x) = \{y \in \mathcal{Y}_{\text{known}} : p(y; x) > \alpha\}$ (with Good-Turing tail awareness for rare species) alongside Energy / NegLabel / RMD bounds and FungiCLEF asymmetric threat thresholds:
  1. `NOISE_ARTEFACT`: Fails bio-purity or NegLabel artefact prompts dominate across active modalities (attaches `ANTHROPOGENIC_THREAT` if `P_threat > 0.35`).
  2. `UNFAMILIAR_BIOLOGICAL`: Bio-purity $\ge 0.55$ AND ($|C(x)| = 0$ OR OOD Energy/RMD fails bounds). Triggers **Hierarchical Taxonomic Backoff** (`Genus -> Family -> Order -> Class` via frozen BioCLIP TreeOfLife + BirdNET/acoustic guilds); if even Order falls below $\tau_{\text{order}}$, output `"No close taxonomic relative above threshold"`.
  3. `AMBIGUOUS`: Low reliability ($\max(\alpha_a, \alpha_v) < 0.35$), unresolved clean conflict, OR $|C(x)| \ge 2$ — triggering **Hierarchical Conformal Roll-Up (`HCC / CRSVP-r`)** (`Genus`/`Family` LCA if informative, else up to $r=3$ sibling taxa).
  4. `KNOWN_SPECIES`: Certified singleton $|C(x)| = 1$ clearing Energy/RMD bounds ($\mathbb{P}(Y \in C(X)) \ge 1 - \alpha$ coverage guarantee; flags `KNOWN_WITH_ECOLOGICAL_ANOMALY` if metadata present and $P_e < \tau_{\text{eco}}$).
- **Scientific Investigation Priority (`0–100`, Tunable Weights):**
  $$\text{Priority} = 100 \times (w_1 N_{\text{novel}} + w_2 R_{\text{cluster}} + w_3 Q_{\text{purity}} + w_4 E_{\text{surprise}} + w_5 C_{\text{endemic/conflict}})$$
  Default weights `(0.30, 0.25, 0.20, 0.15, 0.10)` are exposed as **live interactive sliders** in `PriorityQueue.tsx` for transparent scientific re-ranking.

### 3.4 Section 4D — Decoupled CPU SSL Domain Adapter & HDBSCAN Discovery (`canopy/discovery/`)
- **Two Strictly Decoupled Embedding Spaces:**
  1. **Frozen BioCLIP `512-d` + BirdNET/YAMNet `1024-d`** stay locked to TreeOfLife text prompts for Conformal Open-Set + Taxonomic Backoff.
  2. **Projected SSL Discovery Head (`ssl_adapter.py`, `128-d`):** Residual projector (`skip_proj(x) + MLP(x) -> L2-norm 128-d`) trained in `<3s` on CPU with InfoNCE/NT-Xent over temporal audio neighbors / burst `seq_id` positives + pseudo-labeled neighbors. **De-Collapse Validation Guard:** Logs Silhouette & alignment/uniformity pre vs post SSL; auto-reverts $\gamma \to 0$ if validation degrades. Frozen before Phase 2.
- **PCA-32 HDBSCAN + UMAP-2D Plotting + 4-Check Artefact Filter (`clusterer.py`):**
  - Run `HDBSCAN` (`min_cluster_size >= 3`) directly on **`PCA(n_components=32)` / normalized `128-d` embeddings** (never `UMAP-16`, avoiding density distortion!), keeping **`UMAP(n_components=2)`** strictly for 2D scatter plotting (`PCA` fallback if $N<15$).
  - Tags cluster `ENV_ARTEFACT` if stationary narrowband hum ($\sigma_f < 25\text{ Hz}$, $\overline{\text{ACI}} < 0.12$), broadband rain ($\overline{\text{Flatness}} > 0.65$, $\overline{\text{NDSI}} < -0.20$), static camera foliage (pairwise ROI corr $> 0.92$), or single-sensor locked artifact; otherwise `BIOLOGICAL_CANDIDATE`.
  - Links acoustic & visual unknown clusters at the same `site_id` within `±30 min` across $\ge 2$ events (`cross_modal_links`).

---

## 4. Adaption AI 5-Pillar Pipeline & Credit Governance (`canopy/adaption_pipe/`)

Covers all 5 official announcement features using authorized team member keys (`1,250 × 3 = 3,750` credits for a 3-person team, scaling cleanly to any $N$) with **35% untouched reserve for 12:00 AM** and **workspace key-affinity** (exchange downloaded local files between keys; never share `dataset_id` across keys):

| Phase | Adaption Pillar | Pool Share | Key Owner (N=3) | Deliverable & SDK Guard |
| :--- | :--- | :---: | :--- | :--- |
| **Phase 1 (`T+0`)** | `Adaptive Data` Pilot (50 rows) | **8%** | `member_1` | Verify `column_mapping`, `blueprint`, credits/row |
| **Phase 2 (`T+2h`)** | Core `Adaptive Data` + `datasets.augment` + `get_evaluation` | **22%** | `member_1` | Grounded `species_ecology_adapted.parquet` + `score_before -> score_after` receipt |
| **Phase 3 (`T+3h`)** | `Invent` (`instruction_dataset`, 450 rows, `estimate=True`) | **10%** | `member_2` | Adversarial overlap, fog, noise, range-shift & QA pairs (`85%` train / `15%` stress eval) |
| **Phase 4 (`T+5h`)** | `AutoScientist` SFT (`>=1,000` rows, `Qwen/Qwen3.5-0.8B` / `gemma-3-4b-it`) | **20%** | `member_2` | Fine-tuned **CANOPY-EcoReasoner** (`canopy_sft_upload.jsonl` = `1,300` rows) + `.tgz` checkpoint + `best_win_rate` receipt |
| **Phase 5 (`T+7h+`)** | `Stacks` (`file_search`, `agentic_memory=False`, `self_improvement=False`) + `Responses` | **5%** | `member_1` | Cached demo dossiers (`store=False`) + Tier 2 local GGUF / Tier 3 deterministic fallback |
| **Phase 6 (`12:00 AM`)** | **Untouched Midnight Quest / Eval Reserve** | **35%** | `member_3` | Reserved strictly for 12 AM extra mission task / authorized test-time reasoning |

- **3-Tier Inference & Fallback:** `Tier 1` (Online `stack:canopy-ecoreasoner-eval` with `file_search`) -> `Tier 2` (Optional quantized local `Qwen3.5-0.8B` GGUF, 4s timeout) -> `Tier 3` (Always-on deterministic math/taxonomy template synthesizer).
- **Immutable Receipts:** Every SDK call writes `data/adaption_receipts/<run_id>.json` and inserts into `adaption_runs`.

---

## 5. Dataset Strategy & 4-Mode Universal Drop Evaluator

1. **Pre-Midnight Benchmark Bundle (Real Public + Explicitly Marked Synthetic):**
   - **Known Reference Bank (`known_enroll` / `known_val` / `known_test`):** Split strictly by `site_id`/`seq_id` using **keyless real Western Ghats / Nilgiris iNaturalist API v1 (`sounds=true` & `photos=true`, `place_id=53229/100697`, full-res `large.` URLs + `/v1/taxa?id=` ancestors) + GBIF v1 (`mediaType=Sound`) + `bioamla/scp-frogs-inat-v1` + Adaption-grounded ecology table** (with optional **Xeno-canto API v3** if `XENO_CANTO_API_KEY` is provided; legacy v2 is retired). Zero test IDs in Adaption/AutoScientist training.
   - **Held-Out Unseen Species (`is_held_out=1`, `>= 4` real Nilgiris species):** Excluded from reference prototypes, covariance fitting, conformal calibration, and training to measure true open-set AUROC, FPR@95TPR, Taxonomic Backoff, and HDBSCAN NMI.
   - **Real Noise Split (`ESC-50` + real ambient frames) + Controlled `[SYNTHETIC]` Stress Split:** Wind/rain/chainsaw/blank frames + SNR/fog/blur/overlap stress tests reported strictly in separate `[SYNTHETIC STRESS TEST]` tables.
2. **4-Mode Universal Drop & Question Evaluator (`scripts/evaluate_drop.py` & `POST /api/evaluate_drop` / `POST /api/mission/solve`):**
   - Supports **(1) Multimodal media**, **(2) Single-modality media**, **(3) Tabular acoustic/ecological CSV/JSON/Parquet** (using frozen Phase-1 `StandardScaler` + interval matching), and **(4) Structured Text / JSON Questions** (extracts telemetry/constraints -> runs deterministic math -> adjudicates via frozen `CANOPY-EcoReasoner` with zero test-set weight updates).

---

## 6. Repository Structure & Key Artifacts

```text
Ootyhacks/
├── docs/
│   ├── PS2_1.pdf                         # Official Mission 02 brief
│   ├── PRD.md                            # This 4-agent audited specification (v2.1)
│   ├── DATASET_CARD.md                   # Exact splits, CC licenses, cleaning & dedup counts
│   ├── BENCHMARK_REPORT.md               # Auto-generated non-leaky evaluation & leakage audit
│   ├── ADAPTION_UTILIZATION_REPORT.md    # Credit receipts & 5-pillar Adaption proof
│   ├── REFERENCES_AND_RESEARCH.md        # Verified DOIs/arXiv citations (BioCLIP, NDSI, ACI, HDBSCAN, etc.)
│   └── DEMO_RUNBOOK_AND_CHECKLIST.md     # Offline check, 3/5-min script, GDrive/GitHub checklist
├── canopy/
│   ├── config.py, db.py
│   ├── ingest/    (schema_adapter.py, cleaner.py, dataset_fetcher.py)
│   ├── audio/     (dsp.py, event_segmenter.py, embedder.py)
│   ├── vision/    (quality.py, detector.py, embedder.py)
│   ├── fusion/    (ecology.py, multimodal.py, openset.py, tabular_encoder.py)
│   ├── discovery/ (ssl_adapter.py, clusterer.py, priority.py)
│   ├── adaption_pipe/ (adapt_data.py, invent_stress.py, train_custom_model.py, dossier.py)
│   ├── eval/      (benchmark.py, leakage_audit.py)
│   └── api/       (main.py, schemas.py, routes.py, mission_routes.py)
├── frontend/src/
│   ├── pages/     (LiveTriage, DiscoveryClusters, EcologicalTrends, PriorityQueue, ProvenanceEval)
│   └── components/(layout, common, triage, clusters, trends, priority, provenance, mission/MissionPanelSlot)
├── tests/         (test_ingest_cleaning, test_audio_dsp, test_vision_quality, test_fusion_openset, test_discovery_cluster, test_api_e2e, test_evaluate_drop_and_questions)
├── scripts/       (setup_env.py, warm_models.py, seed_demo.py, freeze_pipeline.py, evaluate_drop.py, package_submission.py)
├── data/          (canopy.db, manifests/, adaption_receipts/, adaption_work/, stress_test/, midnight_drop/)
├── models_cache/  (BioCLIP, BirdNET V2.4 ONNX, YAMNet ONNX, YOLOv8n/MegaDetector ONNX, frozen_manifest.json)
├── README.md
└── .env.example
```

---

## 7. Full-Stack Data, API & UI Contract

- **SQLite WAL Schema (`14` tables in `canopy/db.py`):** `schema_migrations`, `site_baselines`, `species_reference`, `taxonomic_anchors`, `ingest_batches`, `observations`, `discovery_clusters`, `cross_modal_links`, `detections`, `sub_events`, `adaption_runs`, `mission_tasks`, `benchmark_history`, `demo_scenarios`, with `float32` L2-normalized vector BLOBs (`4096B` audio, `2048B` BioCLIP-v1 / variable-dim model-tagged vision, `512B` SSL) and full indexing.
- **FastAPI Endpoints (`23` routes in `routes.py` + `mission_routes.py`):** Bounded `ThreadPoolExecutor(max_workers=2)` for CPU jobs, strict static `/media` whitelist with range requests, plus dedicated `/api/evaluate_drop`, `/api/mission/solve`, `/api/mission/tasks`, `/api/mission/plugins/register`, and `/api/admin/register_prototype`.
- **5-View Projector-Ready (16:9) React + Vite Dashboard + Isolated `MissionPanelSlot`:**
  1. `LiveTriage.tsx` — 5 deterministic 1-click scenarios, pixel-synced `InteractiveSpectrogram` (**Log-Mel | PCEN toggle** + clickable `[t, f]` event boxes), `ClaheDehazeViewer` clip-path slider with multi-ROI SVGs, **"Evidence Tug-of-War"** Modality Weight & Conflict Inspector (with explicit *"Metadata unavailable — plausibility check skipped"* state when telemetry missing), 4-Way Gate, Taxonomic Backoff stepper (with cutoff *"No close taxonomic relative above threshold"*), Priority Gauge, Grounded Dossier.
  2. `DiscoveryClusters.tsx` — **"Uncharted Islands" Canvas-accelerated pan/zoom UMAP/PCA scatter** (Known clusters, muted Noise/Artefact belt, glowing Unknown Biological islands, convex hulls & cross-modal dashed arcs), `BIOLOGICAL_CANDIDATE` vs `ENV_ARTEFACT` cards, cluster detail drawer with prototype hot-swap button.
  3. `EcologicalTrends.tsx` — Elevation band distribution, 24h Diel Activity Heatmap, site metrics, ecological anomaly feed.
  4. `PriorityQueue.tsx` — Filterable ranked triage table (`0–100`) with **interactive Priority Weight Sliders** (`N_novel`, `R_cluster`, `Q_purity`, `E_surprise`, `C_endemic`) updating ranks live + inline evidence/dossier drawer.
  5. `ProvenanceEval.tsx` — Dataset Card, cleaning/dedup audit, Adaption `score_before -> score_after` & AutoScientist receipts, non-leaky benchmark charts.
  - **Slide-Over `MissionPanelSlot.tsx`:** Mounted in `AppShell.tsx` preserving view state, hosting `QuestionSolverTab`, `DropEvaluatorTab` (with Frozen-Weights Lock badge), `PrototypeHotSwapTab`, and schema-driven `MissionLogTab` powered by `GET /api/mission/plugins`.

---

## 8. Non-Leaky Verification, Benchmark & Submission Packaging

### 8.1 Automated `pytest` & `audit_no_leakage()` Gates
- **Unit & E2E Tests:** `test_ingest_cleaning.py` (`4A-U1..U8`), `test_audio_dsp.py` (`4B-A1..A6` + PCEN check), `test_vision_quality.py` (`4B-V1..V6`), `test_fusion_openset.py` (`4C-1..5`, `4E-1..5` + metadata-skipped & backoff cutoff), `test_discovery_cluster.py` (`4D-1..4`, `4F-1`), `test_api_e2e.py` (`API-1..4`), `test_evaluate_drop_and_questions.py` (`DROP-1..3` verifying all 4 input modes, question edge cases, and byte-identical pre/post eval model checksums).
- **Automated Leakage Audit (`leakage_audit.py`):** Verifies zero `obs_id` overlap, zero canonicalized species overlap with `is_held_out=1`, zero `SHA-256`/`dHash`/`MFCC` cross-split duplicates, and zero `AutoScientist` training ID/prompt contamination before emitting `BENCHMARK_REPORT.md`.

### 8.2 Verified Literature & Dual Submission Packager (`scripts/package_submission.py`)
- **Verified Citations (`docs/REFERENCES_AND_RESEARCH.md`):** BioCLIP (Stevens et al., CVPR 2024) & BioCLIP 2 (Gu et al., arXiv:2505.23883), AudioSet/YAMNet (Gemmeke et al., ICASSP 2017; Plakal & Ellis), BirdNET (Kahl et al., 2021) & Perch (Ghani et al., 2023), PCEN (Wang et al., 2017), NDSI (Kasten et al., 2012), ACI (Pieretti et al., 2011), HDBSCAN (Campello et al., 2013; McInnes et al., 2017), UMAP (McInnes et al., 2018), InfoNCE/SimCLR (Oord et al., 2018; Chen et al., 2020), iWildCam/MegaDetector/WILDS/Mothbox (Beery et al., 2018–2021; Koh et al., 2021; Quitmeyer et al., 2025), Open-Set, MCM, Energy, NegLabel, RMD & Conformal Taxonomy (Scheirer et al., 2013; Liu et al., 2020; Ren et al., 2021; Ming et al., 2022; Jiang et al., 2024; Mortier et al., AISTATS 2025; den Hengst et al., NeurIPS 2025; Xie et al., 2025), Geo Priors (Mac Aodha et al., ICCV 2019), FungiCLEF Winners (Wolf et al., 2024; Etheredge, 2025), Dark Channel Prior & CLAHE (He et al., 2011; Zuiderveld, 1994), ESC-50 (Piczak, 2015) & Xeno-canto (Vellinga & Planqué, 2015).
- **Automated Packaging (`scripts/package_submission.py --mode both`):** Enforces pre-pack checks (no leaked `.env`/secrets, 100% `pytest` pass, clean `npm run build`, freshly generated `BENCHMARK_REPORT.md` & `ADAPTION_UTILIZATION_REPORT.md`) and outputs both:
  1. Clean **GitHub repo** (code, tests, manifests, docs, zero binary bloat/secrets), and
  2. Self-contained **Google Drive Bundle + ZIP** (`dist/CANOPY_OS_OotyHacks2026_Mission02_<ts>.zip`) with `00_START_HERE_README.md`, `SUBMISSION_MANIFEST.json`, full source + prebuilt `frontend/dist/`, sample SQLite DB & demo media (`<30 MB`), Adaption JSON receipts, benchmark/pytest reports, and demo video/screenshots slot.

---

## 9. Implementation Execution Sequence

1. **Step 1 — Environment, Models & Data Foundation:** Create `.venv`, install verified CPU wheels, download/verify `BioCLIP` + `BirdNET V2.4 ONNX` + `YAMNet ONNX` + `YOLOv8n/MegaDetector ONNX` into `models_cache/`, build `db.py`, `ingest/` + `dataset_fetcher.py` (keyless iNaturalist/GBIF + ESC-50 + optional XC v3 + held-out split).
2. **Step 2 — Adaption Pilot + Core Data + Invent + AutoScientist:** Execute Phase 1–4 Adaption runs (`score_before -> score_after` + `invent` + `AutoScientist` SFT `CANOPY-EcoReasoner` + offline `Stacks`/fallback), saving immutable receipts.
3. **Step 3 — Core Intelligence Engine & Tests:** Implement `audio/`, `vision/`, `fusion/` (4-way gate + taxonomic backoff + plausibility + tabular encoder), `discovery/` (SSL InfoNCE + UMAP/HDBSCAN + artefact filter + priority), and full unit tests (`pytest`).
4. **Step 4 — FastAPI + Question/Drop Solver + React/Vite 5-View UI:** Build `api/` (all 23 routes + `MissionPanelSlot`), seed 5 deterministic demo scenarios, build 16:9 frontend (`npm run build`), run `eval/benchmark.py` + E2E tests.
5. **Step 5 — 12:00 AM Mission & Held-Out Drop Execution:** Run `scripts/evaluate_drop.py` cleanly on judges' test data/questions (strict zero-training on eval set), integrate any new midnight bonus task via `MissionPanelSlot` + reserved 35% Adaption credits, re-verify `pytest`, and package Google Drive ZIP + GitHub push via `scripts/package_submission.py`.
