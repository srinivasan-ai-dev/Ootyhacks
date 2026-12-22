# OOTY HACKS 2026 — Final Portal Submission Copy

> Portal Opens: Wednesday, 23 Dec 2026, 12:00 AM IST | Portal Closes: Thursday, 24 Dec 2026, 11:59 PM IST  
> Website: https://ootyhacks.hackhere.in (Select **Final Portal** -> Team ID + Leader Mobile Number)  
> Remember: Click **Lock & Submit Final Project** (saving a draft alone does NOT count!).

---

## 1. Project Title (Mandatory)
```text
CANOPY-OS: Offline Multimodal Biodiversity Discovery, Open-Set Recognition & Sampling-Bias Corrected Occupancy Intelligence
```

---

## 2. Executive Summary (Copy-Paste Ready)
```text
PROBLEM:
Passive acoustic monitors and camera traps in complex montane ecosystems (Nilgiris / Western Ghats) suffer from two critical failures: (1) closed-set wildlife classifiers force unknown species, overlapping calls, fog-degraded images, and wind/rain noise into false known labels; and (2) raw monitoring counts severely distort ecological trends when sensor uptime, ambient noise, and firmware false-positive rates shift over time (as exposed in the 12th-hour bonus mission, "The Ghost Population").

SOLUTION:
CANOPY-OS is an offline-first, CPU-optimized multimodal biodiversity discovery and sampling-bias correction platform built on FastAPI, SQLite WAL, and a 6-view React + Vite dashboard. On raw media (Mission 02: Beyond the Canopy), it runs a dual-rate bioacoustic DSP pipeline (Log-Mel + PCEN spectrograms, NDSI, normalized ACI, HPSS harmonic ratio, and 3-band overlapping call segmentation) paired with YAMNet ONNX and BirdNET V2.4 ONNX, plus nocturnal-safe image quality diagnostics, non-destructive LAB-space CLAHE dehazing, YOLOv8n ONNX multi-animal ROI isolation, and BioCLIP embeddings. Every observation passes through reliability-weighted multimodal fusion ("Evidence Tug-of-War" conflict resolution), a calibrated 4-Way Open-Set Gate (KNOWN_SPECIES, UNFAMILIAR_BIOLOGICAL, NOISE_ARTEFACT, AMBIGUOUS), and Hierarchical Taxonomic Backoff (13 Tree-of-Life vision anchors + 3 acoustic guild anchors), followed by PCA-32 HDBSCAN clustering and UMAP-2D discovery islands with tunable 0-100 Scientific Investigation Priority sliders.

12TH-HOUR BONUS ("THE GHOST POPULATION"):
CANOPY-OS cleans all 6 supplementary CSVs offline with strict CAL-only covariate imputation (preventing 1,652 orphan row joins across 743 raw survey_id casing mismatches, deduplicating 1,153 rows, recovering 19 corrupted -5.0 effort surveys to leave 443 truly dead zero-effort sensors, and normalizing percent scores, string booleans, negative counts, and out-of-range covariates). Trained strictly on the 60 CAL sites with zero BLIND leakage, an exact 16-state Dynamic Royle-Link False-Positive Occupancy HMM jointly models covariate-dependent TPR/FPR and habitat-driven colonization/persistence across W0-W3. It exposes a 2.28x false-positive surge on Firmware F2 (3.87% -> 8.83%) that created a false biodiversity boom mirage in SOUTH (naive +11.5 pp vs true -4.0 pp, bias shift +15.5 pp) while masking severe collapses in CENTRAL (-12.8 pp), SP01 (-35.1 pp), SP03 (-34.1 pp), SP07 (-20.4 pp vs naive -3.3 pp), and SP05 (-12.6 pp vs naive -1.7 pp). An exact scipy.optimize.milp 0-1 integer linear program selects 21 BLIND sites (5 CENTRAL, 9 NORTH, 7 SOUTH) within the exact 30/30 resource budget (+111.18% higher Value-of-Information than feasible random selection across 200/200 feasible trials).

ADAPTION AI INTEGRATION & VERIFICATION:
CANOPY-OS integrates Adaption AI with immutable local JSON receipts: Adaptive Data grounding improved dataset quality from 8.0 to 8.7 (+8.7%), AutoScientist fine-tuned google/gemma-3-4b-pt across 1,080 rows (69.7% best win rate vs 0.75 target; 50 seed + 1,030 template rows), and the frozen evaluation stack (stack:canopy-ecoreasoner-eval) runs with deterministic offline failover. On site-grouped 5-fold CAL cross-validation, the Dynamic HMM cut Brier score 4.1x (0.2571 -> 0.0631), cut Log-Loss 14.5x (2.9598 -> 0.2045), raised ROC-AUC to 0.9745, raised Local-Loss AUC to 0.9528, and cut species-wave trend MAE 10.6x (0.1929 -> 0.0182). Core PS2 achieves Audit Passed: True, Open-Set AUROC 0.8452, Noise Rejection 1.0000 (n=1), Audio-Only F1 1.0000 (n=2), Zero-Shot Image-Only F1 0.4444 (n=12), HDBSCAN Unseen Cluster NMI 0.5501, and Silhouette 0.4729, backed by isolated pytest verification.

IMPACT:
Conservation teams get an auditable, offline-ready platform that discovers truly disappearing species instead of merely counting detections, prevents wasted field expeditions on sensor mirages, and targets scarce ranger budgets where ecological risk and uncertainty are highest.
```

---

## 3. GitHub / Git Repository Link (Mandatory)
```text
https://github.com/srinivasan-ai-dev/Ootyhacks
```
*(Ensure repo visibility is **Public** or accessible to evaluators before clicking Lock & Submit!)*

---

## 4. Presentation / Drive Link (Optional — Set to "Anyone with the link")
Upload the final self-contained submission bundle (`dist/CANOPY_OS_OotyHacks2026_Mission02_*.zip`) plus any slide deck PDF to Google Drive, set sharing to **Anyone with the link (Viewer)**, and paste the link here.

---

## 5. Live Demo / Video URL (Optional — Set to "Anyone with the link")
Record a crisp 2–3 minute screen walkthrough of `http://127.0.0.1:8000` (OBS / Windows Game Bar `Win+Alt+R`):
1. `0:00–0:20` — **Hook:** Why closed-set classifiers & raw counts lie.
2. `0:20–1:15` — **Ghost Population Tab:** Show `SOUTH` mirage (`+11.5 pp` naive vs `-4.0 pp` true), `SP07` hidden crash (`-20.4 pp`), `2.28×` F2 FPR jump, CV table (`Brier 0.0631`, `AUC 0.9745`), and click **Solve MILP** (`30/30` budget, `21` BLIND sites).
3. `1:15–2:15` — **Live Triage Tab:** Click `Misty Camera + Crisp Call` (drag CLAHE slider + show `alpha_v = 0.10` vs `alpha_a = 1.00`), `Unknown Amphibian Backoff` (`Anura Nocturnal Amphibian Guild`), and `Wind & Rain Noise Decoy` (`NOISE_ARTEFACT`).
4. `2:15–2:45` — **Uncharted Clusters + Priority Queue + Provenance & Eval:** Show UMAP islands, drag priority weight sliders live, and show Adaption AI receipts (`8.0 -> 8.7`, `69.7%` win rate).
Upload to YouTube (Unlisted) or Google Drive (**Anyone with the link**).

