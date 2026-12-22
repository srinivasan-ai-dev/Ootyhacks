# CANOPY-OS Dataset Card & Provenance

## 1. Transparent Data Splits & Provenance (`data/canopy.db`, deduplicated `is_duplicate=0`)
| Source Split | Origin & License | Image Count | Audio Count | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Real Biodiversity Field Media (`field`)** | iNaturalist Research-Grade API v1 (CC-BY / CC0 / CC-BY-NC) | 12 | 11 | Global research-grade reference records matching catalog taxa (see geographic note below). |
| **Unlabelled Discovery Pool (`unlabelled`)** | iNaturalist / Unlabelled field imagery | 3 | 0 | Held out from supervised metrics; used for open-set discovery clustering (`DISC-MYSTERY-*`). |
| **Controlled Stress Test (`stress`, `[SYNTHETIC]`)** | Deterministic DSP / Dark-Channel / Gaussian Blur Fixtures | 2 | 4 | Explicitly tagged `source_split=stress`; excluded from clean accuracy. |

## 2. Open-Set Isolation Policy
- **Known Reference Species (`is_held_out=0`, 10):** `Nilgiritragus hylocrius`, `Macaca silenus`, `Semnopithecus johnii`, `Ratufa indica`, `Bos gaurus`, `Rusa unicolor`, `Montecincla cachinnans`, `Eumyias albicaudatus`, `Pavo cristatus`, `Myophonus horsfieldii`
- **Held-Out Unseen Species (`is_held_out=1`, 4):** `Raorchestes signatus`, `Martes gwatkinsii`, `Anthus nilghiriensis`, `Nyctibatrachus major` *(strictly excluded from prototypes & Adaption training)*

## 3. Sample Size & Geographic Provenance Disclosures
- **Small Pilot Evaluation Splits:** Clean benchmark metrics (`EVAL-20261220013540-1d1409`) report `Image-Only Macro-F1 = 0.4444` (`n=12`), `Audio-Only Macro-F1 = 1.0000` (`n=2`), and `Noise Rejection = 1.0000` (`n=1`). These are honest pilot-scale hackathon checks, not population-level benchmarks.
- **Geographic Distribution Note (`data/manifests/inat_manifest.json`):** Because `inat_taxon_id` photo fetches ran without a strict `place_id=53229` filter, several research-grade proxy images originate outside the Western Ghats (e.g., Bhutan/NE India, East/South Africa, East Asia; and `inat_taxon_id=41796` maps to Pine Marten records in Scotland/Ireland as a visual proxy for held-out `Martes gwatkinsii`). Three taxon IDs (`506704`, `1086`, `131238`) returned HTTP `422` during initial fetch and were skipped gracefully.

## 4. Cleaning & Integration Audit
- **Total Clean Deduplicated Observations (`canopy.db`):** `30`
- **Missing Metadata Imputed (flagged in `imputed_fields_json`):** `13`
- **Duplicates Collapsed (`SHA-256` / `dHash` / `MFCC`):** `3`
- **Taxonomic Synonyms Canonicalized:** `0`
- **12th-Hour Bonus (`THE GHOST POPULATION`):** 6 offline CSVs (`data/midnight_drop/ghost_population/`), strictly split `CAL=60` vs `BLIND=60` with **CAL-only covariate imputation** (`1,652` orphan row joins prevented across `743` raw bad `survey_id` keys, `1,153` dups removed, `443` dead zero-effort sensors neutralized, `19` corrupted `-5.0` effort surveys recovered).
