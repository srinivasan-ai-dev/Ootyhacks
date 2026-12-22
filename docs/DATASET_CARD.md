# CANOPY-OS Dataset Card & Provenance

## 1. Transparent Data Splits & Provenance
| Source Split | Origin & License | Image Count | Audio Count | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Real Biodiversity Field Media** | iNaturalist Research-Grade API v1 (CC-BY / CC0 / CC-BY-NC) | 12 | 12 | Western Ghats (`place_id=53229`) & Nilgiris catalog taxa |
| **Controlled Stress Test (`[SYNTHETIC]`)** | Deterministic DSP / Dark-Channel / Gaussian Blur Fixtures | 2 | 3 | Explicitly tagged `source_split=stress`; excluded from clean accuracy |

## 2. Open-Set Isolation Policy
- **Known Reference Species (`is_held_out=0`, 10):** Nilgiritragus hylocrius, Macaca silenus, Semnopithecus johnii, Ratufa indica, Bos gaurus, Rusa unicolor, Montecincla cachinnans, Eumyias albicaudatus, Pavo cristatus, Myophonus horsfieldii
- **Held-Out Unseen Species (`is_held_out=1`, 4):** Raorchestes signatus, Martes gwatkinsii, Anthus nilghiriensis, Nyctibatrachus major *(strictly excluded from prototypes & Adaption training)*

## 3. Cleaning & Integration Audit
- **Total Records Ingested:** `33`
- **Missing Metadata Imputed (flagged in `imputed_fields_json`):** `13`
- **Duplicates Collapsed (`SHA-256` / `dHash` / `MFCC`):** `3`
- **Taxonomic Synonyms Canonicalized:** `0`
