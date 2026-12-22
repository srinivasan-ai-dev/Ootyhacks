# Mission 02 Bonus Report — THE GHOST POPULATION

- **Generated (UTC):** `2026-12-22T15:40:06Z`
- **Execution Mode:** `OFFLINE_FROZEN_CAL_TO_BLIND` (zero leakage: `CAL=60`, `BLIND=60`)
- **Runtime:** `7635.9 ms` | **Bootstrap Ensemble:** `5` site-block draws

## 1. Multi-Source Data Cleaning & Forensic Audit
| Dataset | Raw -> Clean | Key Fixes |
| :--- | :---: | :--- |
| `sites.csv` | 120 -> 120 | Strict `CAL` (60) vs `BLIND` (60) partition |
| `habitat_by_wave.csv` | 492 -> 480 | 12 dups removed, 25 casing fixes, 16 out-of-range `[0,1]` clamped, 44 nulls imputed |
| `surveys.csv` | 5864 -> 5760 | 104 dups removed, 548 casing fixes, 462 dead sensors (`active_minutes=0` neutralized), 110 OOB clamped, 34 effort clamped |
| `detector_outputs.csv` | 58637 -> 57600 | 1037 dups removed, 1395 casing fixes (prevented 591 orphan joins!), 211 string booleans, 260 `%` scores, 195 OOB scores, 135 negative counts clamped |

## 2. Firmware Shift & Sampling-Bias Diagnosis (`CAL` Ground Truth)
- **Firmware F1:** TPR = `0.2423`, **FPR = `0.0384`** (`n=19126`)
- **Firmware F2:** TPR = `0.2944`, **FPR = `0.0885`** (`n=7307`, **2.30x false-positive surge!**)
- `SOUTH` migrated 100% to `F2` in `W2–W3`, inflating naive ever-detected rates into a false biodiversity increase mirage while hiding true declines.

## 3. Site-Grouped 5-Fold Cross-Validation Ablation (`CAL` Out-of-Fold)
| Model | Brier Score ↓ | Log-Loss ↓ | ROC-AUC ↑ | ECE ↓ | Local-Loss AUC ↑ | Region-Wave MAE ↓ | Species-Wave MAE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Ever-Detected (`max(y)`) | `0.2562` | `2.9502` | `0.7448` | `0.2562` | `0.6605` | `0.1829` | `0.1913` |
| Static Royle-Link (no prior) | `0.0973` | `0.3121` | `0.9354` | `0.0165` | `0.9044` | `0.0209` | `0.0715` |
| Static Royle-Link + Habitat | `0.0874` | `0.2812` | `0.9497` | `0.0194` | `0.9219` | `0.0085` | `0.0231` |
| **Dynamic Royle-Link HMM (CANOPY-OS)** | `0.0636` | `0.2062` | `0.9741` | `0.0272` | `0.9534` | `0.0121` | `0.0183` |

## 4. Regional Biodiversity Trends (`BLIND` Independent Inference)
| Region | W0 Naive -> W3 Naive | Naive Δ | W0 True -> W3 True | Corrected Δ | Bias Shift | Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **CENTRAL** | `0.700 -> 0.640` | `-0.060` | `0.583 -> 0.459` | **`-0.124`** | `+0.064` | `GENUINE_DECLINE` |
| **NORTH** | `0.695 -> 0.530` | `-0.165` | `0.541 -> 0.450` | **`-0.091`** | `-0.074` | `GENUINE_DECLINE` |
| **SOUTH** | `0.665 -> 0.780` | `+0.115` | `0.547 -> 0.505` | **`-0.042`** | `+0.157` | `FALSE_INCREASE_MIRAGE` |

## 5. Species-Level Ghost Declines & Mirages (`BLIND` Sites)
| Species | Guild | IUCN Wt | Naive Δ | Corrected Δ (90% CI W3) | Exp. Blind Losses | Diagnosis |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **SP01** | canopy_bird | 3 | `-0.200` | `-0.366` (`[0.13, 0.19]`) | `26.11` | `GHOST_DECLINE_UNDERREPORTED` |
| **SP03** | amphibian | 2 | `-0.300` | `-0.329` (`[0.34, 0.44]`) | `23.65` | `GENUINE_DECLINE` |
| **SP07** | ground_mammal | 4 | `-0.033` | `-0.197` (`[0.17, 0.23]`) | `19.65` | `GHOST_DECLINE_UNDERREPORTED` |
| **SP05** | understory_bird | 2 | `-0.017` | `-0.123` (`[0.18, 0.21]`) | `14.74` | `GHOST_DECLINE_UNDERREPORTED` |
| **SP02** | ground_mammal | 1 | `-0.083` | `-0.048` (`[0.67, 0.77]`) | `6.43` | `FALSE_DECLINE_EFFORT_DROP` |
| **SP08** | amphibian | 2 | `-0.033` | `-0.025` (`[0.76, 0.81]`) | `4.37` | `STABLE` |
| **SP09** | nocturnal_mammal | 3 | `+0.033` | `-0.021` (`[0.29, 0.37]`) | `10.95` | `STABLE` |
| **SP06** | canopy_bird | 1 | `+0.083` | `-0.008` (`[0.64, 0.73]`) | `8.86` | `FALSE_INCREASE_MIRAGE` |
| **SP10** | understory_bird | 1 | `-0.017` | `+0.080` (`[0.68, 0.73]`) | `4.15` | `MASKED_RECOVERY` |
| **SP04** | nocturnal_mammal | 4 | `+0.200` | `+0.181` (`[0.49, 0.61]`) | `3.59` | `GENUINE_INCREASE` |

## 6. Exact 30-Unit Field-Verification Site Selection (`scipy.optimize.milp`)
- **Pool:** `BLIND_ONLY` (`60` BLIND sites — CAL already verified)
- **Budget Used:** **`30 / 30`** units | **Sites Selected:** `21`
- **Region Counts (`>= 2` required each):** `{'CENTRAL': 5, 'NORTH': 9, 'SOUTH': 7}`
- **Value-of-Information (VoI):** `143.9149` (**`+0.00%`** vs Greedy, **`+111.70%`** vs Random 200-trial avg)

| Site | Region | Cost | Elev (m) | VoI | VoI/Cost | Mean W3 Occ | Exp. Local Losses |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SITE-041` | CENTRAL | 1 | 1622 | `8.034` | `8.034` | `0.772` | `1.48` |
| `SITE-040` | CENTRAL | 1 | 1596 | `6.881` | `6.881` | `0.269` | `2.84` |
| `SITE-001` | CENTRAL | 2 | 919 | `7.379` | `3.689` | `0.789` | `1.92` |
| `SITE-074` | CENTRAL | 1 | 1143 | `3.131` | `3.131` | `0.398` | `2.24` |
| `SITE-063` | CENTRAL | 3 | 716 | `9.026` | `3.009` | `0.451` | `2.77` |
| `SITE-114` | NORTH | 1 | 1491 | `10.226` | `10.226` | `0.595` | `2.87` |
| `SITE-062` | NORTH | 1 | 1071 | `8.969` | `8.969` | `0.468` | `2.89` |
| `SITE-004` | NORTH | 1 | 1882 | `6.758` | `6.758` | `0.410` | `1.29` |
| `SITE-026` | NORTH | 1 | 654 | `5.905` | `5.905` | `0.360` | `0.68` |
| `SITE-077` | NORTH | 1 | 1886 | `4.432` | `4.432` | `0.610` | `1.00` |
| `SITE-047` | NORTH | 2 | 1203 | `6.524` | `3.262` | `0.323` | `2.05` |
| `SITE-015` | NORTH | 2 | 809 | `6.370` | `3.185` | `0.406` | `2.97` |
| `SITE-044` | NORTH | 2 | 695 | `6.343` | `3.171` | `0.092` | `2.48` |
| `SITE-039` | NORTH | 2 | 947 | `6.023` | `3.012` | `0.389` | `1.40` |
| `SITE-088` | SOUTH | 1 | 1446 | `7.102` | `7.102` | `0.507` | `1.75` |
| `SITE-099` | SOUTH | 1 | 737 | `7.050` | `7.050` | `0.541` | `1.14` |
| `SITE-009` | SOUTH | 1 | 1640 | `6.311` | `6.311` | `0.231` | `2.20` |
| `SITE-083` | SOUTH | 1 | 1514 | `5.873` | `5.873` | `0.254` | `0.23` |
| `SITE-096` | SOUTH | 1 | 1691 | `5.223` | `5.223` | `0.631` | `2.08` |
| `SITE-031` | SOUTH | 2 | 2045 | `9.085` | `4.543` | `0.551` | `4.33` |
| `SITE-017` | SOUTH | 2 | 1334 | `7.268` | `3.634` | `0.472` | `0.57` |
