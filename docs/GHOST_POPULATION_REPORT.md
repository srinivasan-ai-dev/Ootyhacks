# Mission 02 Bonus Report — THE GHOST POPULATION

- **Generated (UTC):** `2026-12-22T16:42:13Z`
- **Execution Mode:** `OFFLINE_FROZEN_CAL_TO_BLIND` (zero leakage: `CAL=60`, `BLIND=60`)
- **Runtime:** `22677.9 ms` | **Bootstrap Ensemble:** `1 full-CAL fit + 12 site-block bootstrap draws`

## 1. Multi-Source Data Cleaning & Forensic Audit
| Dataset | Raw -> Clean | Key Fixes |
| :--- | :---: | :--- |
| `sites.csv` | 120 -> 120 | Strict `CAL` (60) vs `BLIND` (60) partition |
| `habitat_by_wave.csv` | 492 -> 480 | 12 dups removed, 25 casing fixes, 16 out-of-range `[0,1]` clamped, 45 nulls imputed |
| `surveys.csv` | 5864 -> 5760 | 104 dups removed, 548 casing fixes, 443 dead sensors (`active_minutes=0` neutralized), 110 OOB clamped, 34 effort clamped |
| `detector_outputs.csv` | 58637 -> 57600 | 1037 dups removed, 1395 casing fixes (prevented 1652 orphan row joins across 743 raw bad keys!), 211 string booleans, 260 `%` scores, 195 OOB scores, 135 negative counts clamped |

## 2. Firmware Shift & Sampling-Bias Diagnosis (`CAL` Ground Truth)
- **Firmware F1:** TPR = `0.2425`, **FPR = `0.0387`** (`n=19206`)
- **Firmware F2:** TPR = `0.2941`, **FPR = `0.0883`** (`n=7317`, **2.28x false-positive surge!**)
- `SOUTH` migrated 100% to `F2` in `W2–W3`, inflating naive ever-detected rates into a false biodiversity increase mirage while hiding true declines.

## 3. Site-Grouped 5-Fold Cross-Validation Ablation (`CAL` Out-of-Fold)
| Model | Brier Score ↓ | Log-Loss ↓ | ROC-AUC ↑ | ECE ↓ | Local-Loss AUC ↑ | Region-Wave MAE ↓ | Species-Wave MAE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Ever-Detected (`max(y)`) | `0.2571` | `2.9598` | `0.7440` | `0.2571` | `0.6595` | `0.1846` | `0.1929` |
| Static Royle-Link (no prior) | `0.0973` | `0.3119` | `0.9354` | `0.0171` | `0.9033` | `0.0206` | `0.0715` |
| Static Royle-Link + Habitat | `0.0872` | `0.2807` | `0.9498` | `0.0171` | `0.9210` | `0.0085` | `0.0236` |
| **Dynamic Royle-Link HMM (CANOPY-OS)** | `0.0631` | `0.2045` | `0.9745` | `0.0250` | `0.9528` | `0.0118` | `0.0182` |

## 4. Regional Biodiversity Trends (`BLIND` Independent Inference)
| Region | W0 Naive -> W3 Naive | Naive Δ | W0 True -> W3 True | Corrected Δ | Bias Shift | Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **CENTRAL** | `0.7000 -> 0.6400` | `-0.0600` | `0.5842 -> 0.4566` | **`-0.1276`** | `+0.0676` | `GENUINE_DECLINE` |
| **NORTH** | `0.6950 -> 0.5300` | `-0.1650` | `0.5415 -> 0.4558` | **`-0.0857`** | `-0.0793` | `GENUINE_DECLINE` |
| **SOUTH** | `0.6650 -> 0.7800` | `+0.1150` | `0.5468 -> 0.5065` | **`-0.0403`** | `+0.1553` | `FALSE_INCREASE_MIRAGE` |

## 5. Species-Level Ghost Declines & Mirages (`BLIND` Sites)
| Species | Guild | IUCN Wt | Naive Δ | Corrected Δ (90% CI W3) | Exp. Blind Losses | Diagnosis |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **SP01** | canopy_bird | 3 | `-0.200` | `-0.351` (`[0.12, 0.22]`) | `25.43` | `GHOST_DECLINE_UNDERREPORTED` |
| **SP03** | amphibian | 2 | `-0.300` | `-0.341` (`[0.32, 0.45]`) | `24.24` | `GENUINE_DECLINE` |
| **SP07** | ground_mammal | 4 | `-0.033` | `-0.204` (`[0.15, 0.25]`) | `19.88` | `GHOST_DECLINE_UNDERREPORTED` |
| **SP05** | understory_bird | 2 | `-0.017` | `-0.126` (`[0.17, 0.21]`) | `14.82` | `GHOST_DECLINE_UNDERREPORTED` |
| **SP02** | ground_mammal | 1 | `-0.083` | `-0.037` (`[0.65, 0.78]`) | `5.96` | `FALSE_DECLINE_EFFORT_DROP` |
| **SP08** | amphibian | 2 | `-0.033` | `-0.033` (`[0.75, 0.81]`) | `4.74` | `STABLE` |
| **SP09** | nocturnal_mammal | 3 | `+0.033` | `-0.018` (`[0.27, 0.41]`) | `10.78` | `STABLE` |
| **SP06** | canopy_bird | 1 | `+0.083` | `+0.007` (`[0.64, 0.76]`) | `8.62` | `FALSE_INCREASE_MIRAGE` |
| **SP10** | understory_bird | 1 | `-0.017` | `+0.073` (`[0.67, 0.74]`) | `4.29` | `STABLE` |
| **SP04** | nocturnal_mammal | 4 | `+0.200` | `+0.184` (`[0.47, 0.64]`) | `3.23` | `GENUINE_INCREASE` |

## 6. Exact 30-Unit Field-Verification Site Selection (`scipy.optimize.milp`)
- **Pool:** `BLIND_ONLY` (`60` BLIND sites — CAL already verified)
- **Budget Used:** **`30 / 30`** units | **Sites Selected:** `21`
- **Region Counts (`>= 2` required each):** `{'CENTRAL': 5, 'NORTH': 9, 'SOUTH': 7}`
- **Value-of-Information (VoI):** `144.8869` (**`+0.00%`** vs Greedy, **`+111.18%`** vs Random 200-trial avg)

| Site | Region | Cost | Elev (m) | VoI | VoI/Cost | Mean W3 Occ | Exp. Local Losses |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SITE-041` | CENTRAL | 1 | 1622 | `7.980` | `7.980` | `0.766` | `1.59` |
| `SITE-040` | CENTRAL | 1 | 1596 | `6.771` | `6.771` | `0.265` | `2.90` |
| `SITE-001` | CENTRAL | 2 | 919 | `7.307` | `3.654` | `0.787` | `1.95` |
| `SITE-074` | CENTRAL | 1 | 1143 | `3.154` | `3.154` | `0.398` | `2.25` |
| `SITE-063` | CENTRAL | 3 | 716 | `8.867` | `2.956` | `0.442` | `2.80` |
| `SITE-114` | NORTH | 1 | 1491 | `10.445` | `10.445` | `0.605` | `2.86` |
| `SITE-062` | NORTH | 1 | 1071 | `9.253` | `9.253` | `0.480` | `2.79` |
| `SITE-004` | NORTH | 1 | 1882 | `6.752` | `6.752` | `0.413` | `1.22` |
| `SITE-026` | NORTH | 1 | 654 | `6.047` | `6.047` | `0.365` | `0.69` |
| `SITE-077` | NORTH | 1 | 1886 | `5.081` | `5.081` | `0.603` | `1.02` |
| `SITE-047` | NORTH | 2 | 1203 | `6.661` | `3.331` | `0.324` | `2.06` |
| `SITE-044` | NORTH | 2 | 695 | `6.434` | `3.217` | `0.097` | `2.55` |
| `SITE-015` | NORTH | 2 | 809 | `6.191` | `3.095` | `0.411` | `2.86` |
| `SITE-039` | NORTH | 2 | 947 | `6.094` | `3.047` | `0.391` | `1.41` |
| `SITE-099` | SOUTH | 1 | 737 | `7.172` | `7.172` | `0.535` | `1.14` |
| `SITE-088` | SOUTH | 1 | 1446 | `7.132` | `7.132` | `0.503` | `1.74` |
| `SITE-009` | SOUTH | 1 | 1640 | `6.304` | `6.304` | `0.232` | `2.17` |
| `SITE-083` | SOUTH | 1 | 1514 | `5.872` | `5.872` | `0.250` | `0.27` |
| `SITE-096` | SOUTH | 1 | 1691 | `5.237` | `5.237` | `0.631` | `2.07` |
| `SITE-031` | SOUTH | 2 | 2045 | `9.041` | `4.521` | `0.546` | `4.39` |
| `SITE-017` | SOUTH | 2 | 1334 | `7.093` | `3.546` | `0.483` | `0.58` |
