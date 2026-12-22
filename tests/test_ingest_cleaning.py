"""Tests for Section 4A: Schema adaptation, imputation, SHA/dHash/MFCC dedup & taxonomy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

from canopy.ingest.cleaner import canonicalize_taxon, clean_and_integrate_records, dhash_hamming
from canopy.ingest.schema_adapter import normalize_records


def test_schema_adapter_aliases_and_tabular_features() -> None:
    rows = [
        {
            "cam_loc": "NILGIRI_S01",
            "alt_m": 2250,
            "taxon": "Hemitragus hylocrius",
            "snr_db": 15.2,
            "ndsi": 0.48,
            "mfcc_1": -12.4,
        }
    ]
    norm = normalize_records(rows, source_split="portal")
    assert len(norm) == 1
    assert norm[0]["site_id"] == "NILGIRI_S01"
    assert norm[0]["elevation_m"] == 2250
    assert norm[0]["raw_species_label"] == "Hemitragus hylocrius"
    assert norm[0]["tabular_features"]["snr_db"] == 15.2
    assert norm[0]["tabular_features"]["mfcc_1"] == -12.4


def test_taxonomic_synonym_canonicalization() -> None:
    assert canonicalize_taxon("  hemitragus   hylocrius ") == "Nilgiritragus hylocrius"
    assert canonicalize_taxon("Lion-Tailed Macaque") == "Macaca silenus"
    assert canonicalize_taxon("unknown") is None


def test_missing_imputation_and_dedup(temp_db: Path, tmp_path: Path) -> None:
    img1 = tmp_path / "frame1.jpg"
    img2 = tmp_path / "frame2.jpg"
    arr = np.zeros((120, 120, 3), dtype=np.uint8)
    arr[30:90, 30:90] = [180, 120, 60]
    Image.fromarray(arr).save(img1)
    # Near-identical frame within 3 seconds
    arr2 = arr.copy()
    arr2[0:5, 0:5] = 15
    Image.fromarray(arr2).save(img2)

    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    wav1 = tmp_path / "call1.wav"
    wav2 = tmp_path / "call2.wav"
    sf.write(str(wav1), 0.5 * np.sin(2 * np.pi * 1200 * t), sr)
    sf.write(str(wav2), 0.5 * np.sin(2 * np.pi * 1200 * t), sr)

    records = [
        {"obs_id": "O1", "site_id": "NILGIRI_S01", "captured_at": "2026-12-19T10:00:00Z", "image_path": str(img1), "raw_species_label": "Nilgiri Tahr"},
        {"obs_id": "O2", "site_id": "NILGIRI_S01", "captured_at": "2026-12-19T10:00:03Z", "image_path": str(img2), "raw_species_label": "Sambar Deer"},
        {"obs_id": "O3", "site_id": "UNKNOWN_SITE", "audio_path": str(wav1)},
        {"obs_id": "O4", "site_id": "UNKNOWN_SITE", "audio_path": str(wav2)},
    ]
    cleaned, stats = clean_and_integrate_records(records, db_path=temp_db)
    assert stats["rows_cleaned"] == 4
    assert stats["missing_imputed_count"] >= 3
    assert stats["duplicates_collapsed"] == 2
    assert cleaned[0]["canonical_species_label"] == "Nilgiritragus hylocrius"
    assert cleaned[1]["is_duplicate"] == 1
    assert cleaned[1]["seq_id"] == cleaned[0]["seq_id"]
    assert cleaned[1]["label_conflict_flag"] == 1
    assert cleaned[2]["imputed_fields"]["elevation_m"] == "nilgiri_median_fallback"
    assert cleaned[3]["is_duplicate"] == 1
    assert dhash_hamming(cleaned[0]["image_dhash"], cleaned[1]["image_dhash"]) <= 4

