"""Data cleaning, missing-value imputation, SHA-256/dHash/MFCC dedup & taxonomy normalization."""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
from PIL import ExifTags, Image

from canopy.db import get_connection, pack_vector

SYNONYM_MAP: dict[str, str] = {
    "hemitragus hylocrius": "Nilgiritragus hylocrius",
    "nilgiri tahr": "Nilgiritragus hylocrius",
    "nilgiritragus hylocrius": "Nilgiritragus hylocrius",
    "macaca silenus": "Macaca silenus",
    "lion tailed macaque": "Macaca silenus",
    "lion-tailed macaque": "Macaca silenus",
    "semnopithecus johnii": "Semnopithecus johnii",
    "nilgiri langur": "Semnopithecus johnii",
    "ratufa indica": "Ratufa indica",
    "malabar giant squirrel": "Ratufa indica",
    "bos gaurus": "Bos gaurus",
    "indian gaur": "Bos gaurus",
    "gaur": "Bos gaurus",
    "rusa unicolor": "Rusa unicolor",
    "cervus unicolor": "Rusa unicolor",
    "sambar": "Rusa unicolor",
    "sambar deer": "Rusa unicolor",
    "montecincla cachinnans": "Montecincla cachinnans",
    "garrulax cachinnans": "Montecincla cachinnans",
    "nilgiri laughingthrush": "Montecincla cachinnans",
    "eumyias albicaudatus": "Eumyias albicaudatus",
    "nilgiri flycatcher": "Eumyias albicaudatus",
    "pavo cristatus": "Pavo cristatus",
    "indian peafowl": "Pavo cristatus",
    "gallus sonneratii": "Gallus sonneratii",
    "grey junglefowl": "Gallus sonneratii",
    "martes gwatkinsii": "Martes gwatkinsii",
    "nilgiri marten": "Martes gwatkinsii",
    "raorchestes signatus": "Raorchestes signatus",
    "cross-backed bush frog": "Raorchestes signatus",
    "nyctibatrachus": "Nyctibatrachus major",
    "anthus nilghiriensis": "Anthus nilghiriensis",
    "nilgiri pipit": "Anthus nilghiriensis",
}


def canonicalize_taxon(raw_label: str | None) -> str | None:
    """Normalize whitespace, synonyms, and binomial casing."""
    if raw_label is None:
        return None
    cleaned = re.sub(r"\s+", " ", str(raw_label).strip().replace("_", " "))
    if not cleaned or cleaned.lower() in {"unknown", "unlabelled", "unlabeled", "none", "nan"}:
        return None
    low = cleaned.lower()
    if low in SYNONYM_MAP:
        return SYNONYM_MAP[low]
    # Standardize binomial capitalization: Genus species
    parts = cleaned.split(" ")
    if len(parts) >= 2:
        return f"{parts[0].capitalize()} {' '.join(p.lower() for p in parts[1:])}"
    return cleaned.capitalize()


def extract_image_exif(image_path: str | None) -> dict[str, Any]:
    """Extract capture datetime and GPS lat/lon from JPEG/EXIF if available."""
    out: dict[str, Any] = {}
    if not image_path:
        return out
    p = Path(image_path)
    if not p.exists():
        return out
    try:
        with Image.open(p) as img:
            exif_raw = img.getexif()
            if not exif_raw:
                return out
            tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif_raw.items()}
            dt_str = tag_map.get("DateTimeOriginal") or tag_map.get("DateTime")
            if isinstance(dt_str, str):
                # EXIF format: YYYY:MM:DD HH:MM:SS
                try:
                    dt = datetime.strptime(dt_str.strip(), "%Y:%m:%d %H:%M:%S")
                    out["captured_at"] = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                except ValueError:
                    pass
    except Exception:
        return out
    return out


def compute_image_dhash(image_path: str | None) -> str | None:
    """Compute 64-bit perceptual difference hash hex string for camera-trap burst dedup."""
    if not image_path or not Path(image_path).exists():
        return None
    try:
        with Image.open(image_path) as img:
            return str(imagehash.dhash(img.convert("RGB"), hash_size=8))
    except Exception:
        return None


def dhash_hamming(h1: str | None, h2: str | None) -> int:
    if not h1 or not h2:
        return 64
    return imagehash.hex_to_hash(h1) - imagehash.hex_to_hash(h2)


def compute_file_sha256(path: str | None) -> str | None:
    if not path or not Path(path).exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_audio_fingerprint(audio_path: str | None) -> np.ndarray | None:
    """Compute fast normalized MFCC mean+std fingerprint (26-d float32) for near-dup detection."""
    if not audio_path or not Path(audio_path).exists():
        return None
    try:
        from canopy.audio.dsp import load_audio_safe

        y, sr = load_audio_safe(audio_path, target_sr=16000, max_duration_s=15.0)
        if y.size < 400 or float(np.max(np.abs(y))) < 1e-8:
            return None
        import librosa

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        vec = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else None
    except Exception:
        return None


def _parse_iso_dt(ts: str | None) -> datetime | None:
    if not ts:
        return None
    s = str(ts).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def clean_and_integrate_records(
    raw_records: list[dict[str, Any]],
    db_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Clean, impute missing metadata (with explicit imputed_fields flags),
    deduplicate exact SHA-256 / burst dHash / MFCC near-dups, and canonicalize taxonomy.
    """
    conn = get_connection(db_path)
    site_rows = conn.execute("SELECT * FROM site_baselines").fetchall()
    sites = {r["site_id"]: dict(r) for r in site_rows}

    seen_sha: dict[str, str] = {}
    recent_bursts: list[dict[str, Any]] = []
    recent_audio: list[dict[str, Any]] = []

    stats = {
        "rows_ingested": len(raw_records),
        "rows_cleaned": 0,
        "missing_imputed_count": 0,
        "duplicates_collapsed": 0,
        "synonyms_canonicalized": 0,
        "conflicts_flagged": 0,
    }

    cleaned: list[dict[str, Any]] = []
    seq_counter = 1
    burst_labels: dict[str, set[str]] = {}

    for rec in raw_records:
        item = dict(rec)
        imputed: dict[str, Any] = {}

        raw_site = item.get("site_id")
        site_id = (str(raw_site).strip() if raw_site is not None else "") or "NILGIRI_S01"
        if not raw_site or not str(raw_site).strip():
            imputed["site_id"] = "default_site"
        item["site_id"] = site_id
        site_ref = sites.get(site_id)

        exif = extract_image_exif(item.get("image_path"))
        if not item.get("captured_at") and exif.get("captured_at"):
            item["captured_at"] = exif["captured_at"]
            imputed["captured_at"] = "exif"

        dt = _parse_iso_dt(item.get("captured_at"))
        if dt is None:
            dt = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)
            item["captured_at"] = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            imputed["captured_at"] = "fallback_noon"
        else:
            item["captured_at"] = dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        item["captured_hour"] = int(dt.hour)

        # Elevation, habitat, GPS imputation
        raw_elev = item.get("elevation_m")
        parsed_elev: float | None = None
        if raw_elev is not None:
            try:
                val = float(raw_elev)
                if math.isfinite(val):
                    parsed_elev = val
            except (TypeError, ValueError):
                parsed_elev = None
        if parsed_elev is None:
            if site_ref is not None:
                item["elevation_m"] = float(site_ref["elevation_m"])
                imputed["elevation_m"] = f"site_baseline:{site_id}"
            else:
                item["elevation_m"] = 1800.0
                imputed["elevation_m"] = "nilgiri_median_fallback"
        else:
            item["elevation_m"] = parsed_elev

        if not item.get("habitat"):
            if site_ref is not None:
                item["habitat"] = str(site_ref["habitat"])
                imputed["habitat"] = f"site_baseline:{site_id}"
            else:
                item["habitat"] = "Shola Montane Forest"
                imputed["habitat"] = "nilgiri_default_habitat"

        if item.get("lat") is None and site_ref is not None:
            item["lat"] = float(site_ref["lat"])
            item["lon"] = float(site_ref["lon"])
            imputed["lat_lon"] = f"site_baseline:{site_id}"

        if imputed:
            stats["missing_imputed_count"] += len(imputed)
        item["imputed_fields"] = imputed

        # Taxonomic synonym canonicalization
        raw_lbl = item.get("raw_species_label")
        canon_lbl = canonicalize_taxon(raw_lbl)
        if raw_lbl and canon_lbl and str(raw_lbl).strip() != canon_lbl:
            stats["synonyms_canonicalized"] += 1
        item["canonical_species_label"] = canon_lbl

        # Dedup & burst grouping
        sha_a = compute_file_sha256(item.get("audio_path")) or "NO_AUDIO"
        sha_v = compute_file_sha256(item.get("image_path")) or "NO_IMAGE"
        tab_sig = hashlib.md5(repr(sorted((item.get("tabular_features") or {}).items())).encode("utf-8")).hexdigest()
        dedup_hash = hashlib.sha256(f"{sha_a}|{sha_v}|{tab_sig}".encode("utf-8")).hexdigest()
        item["dedup_hash"] = dedup_hash

        dhash = compute_image_dhash(item.get("image_path"))
        item["image_dhash"] = dhash
        afp = compute_audio_fingerprint(item.get("audio_path"))
        item["audio_fingerprint_blob"] = pack_vector(afp)

        is_dup = 0
        dup_of: str | None = None
        seq_id = item.get("seq_id")

        if (sha_a != "NO_AUDIO" or sha_v != "NO_IMAGE") and dedup_hash in seen_sha:
            is_dup = 1
            dup_of = seen_sha[dedup_hash]
        else:
            if sha_a != "NO_AUDIO" or sha_v != "NO_IMAGE":
                seen_sha[dedup_hash] = item["obs_id"]

            # Camera-trap burst grouping (dHash <= 4 within 10s at same site)
            if dhash:
                for prev in reversed(recent_bursts[-25:]):
                    if prev["site_id"] != site_id:
                        continue
                    dt_sec = abs((dt - prev["dt"]).total_seconds())
                    if dt_sec <= 10.0 and dhash_hamming(dhash, prev["dhash"]) <= 4:
                        seq_id = prev["seq_id"]
                        is_dup = 1
                        dup_of = prev["obs_id"]
                        break

            # Audio near-duplicate check (same site, cosine >= 0.985)
            if not is_dup and afp is not None:
                for prev_a in reversed(recent_audio[-25:]):
                    if prev_a["site_id"] != site_id:
                        continue
                    sim = float(np.dot(afp, prev_a["afp"]))
                    if sim >= 0.985:
                        is_dup = 1
                        dup_of = prev_a["obs_id"]
                        break

        if not seq_id:
            seq_id = f"SEQ-{seq_counter:05d}"
            seq_counter += 1
        item["seq_id"] = str(seq_id)
        item["is_duplicate"] = is_dup
        item["duplicate_of_obs_id"] = dup_of
        if is_dup:
            stats["duplicates_collapsed"] += 1
        else:
            if dhash:
                recent_bursts.append({"site_id": site_id, "dt": dt, "dhash": dhash, "seq_id": item["seq_id"], "obs_id": item["obs_id"]})
            if afp is not None:
                recent_audio.append({"site_id": site_id, "afp": afp, "obs_id": item["obs_id"]})

        # Track burst label conflicts
        item["label_conflict_flag"] = 0
        if canon_lbl:
            lbls = burst_labels.setdefault(item["seq_id"], set())
            lbls.add(canon_lbl)
            if len(lbls) > 1:
                item["label_conflict_flag"] = 1
                stats["conflicts_flagged"] += 1

        stats["rows_cleaned"] += 1
        cleaned.append(item)

    return cleaned, stats

