# CANOPY-OS Non-Leaky Evaluation & Benchmark Report

- **Evaluation ID:** `EVAL-20261220013540-1d1409`
- **Scope:** `PHASE1_VALIDATION`
- **Generated (UTC):** `2026-12-20T01:35:40Z`
- **Model Version:** `canopy-v1.0`

## 1. Automated Leakage Audit Certificate
- **Audit Passed:** `True`
- **Known Reference Species (`is_held_out=0`):** `11`
- **Held-Out Unseen Species (`is_held_out=1`):** `4`
- **Cross-Split Species Overlap:** `[]`
- **SFT Held-Out Contamination Count:** `0`
- **Cross-Split Hash Collisions:** `0`

## 2. Quantitative Metrics (Live Computed)
| Metric | Score | Sample Count |
| :--- | :---: | :---: |
| **Known Species Macro-F1** | `0.5833` | 12 |
| **Known Species Top-1 Accuracy** | `0.5833` | 12 |
| **Open-Set Unknown AUROC** | `0.8452` | 19 |
| **Open-Set FPR @ 95% TPR** | `0.3333` | 19 |
| **Noise & Artefact Rejection Rate** | `1.0000` | 1 |
| **HDBSCAN Unseen Cluster NMI** | `0.5501` | 7 |
| **Cluster Silhouette Score** | `0.4729` | 7 |

## 3. Modality & `[SYNTHETIC STRESS TEST]` Ablation
| Condition | Macro-F1 |
| :--- | :---: |
| Clean Field Samples | `0.5833` |
| Audio-Only Samples | `1.0000` |
| Image-Only Samples | `0.4444` |
| `[SYNTHETIC STRESS TEST]` Corrupted Split | `N/A (no samples in split)` |
