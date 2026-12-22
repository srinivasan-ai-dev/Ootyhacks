"""Schema-agnostic ingestion adapter for audio, image, tabular, and folder drops."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

DEFAULT_ALIASES: dict[str, list[str]] = {
    "obs_id": ["obs_id", "observation_id", "id", "record_id", "sample_id", "uid"],
    "seq_id": ["seq_id", "sequence_id", "burst_id", "event_id"],
    "site_id": ["site_id", "location_id", "cam_loc", "station_id", "station", "site", "location", "place"],
    "captured_at": ["captured_at", "timestamp", "datetime", "date_time", "observed_on", "created_at", "date"],
    "elevation_m": ["elevation_m", "elevation", "alt_m", "altitude", "altitude_m", "elev"],
    "habitat": ["habitat", "biome", "landcover", "vegetation", "habitat_type", "ecosystem"],
    "lat": ["lat", "latitude", "decimal_latitude", "decimallatitude"],
    "lon": ["lon", "lng", "longitude", "decimal_longitude", "decimallongitude"],
    "audio_path": ["audio_path", "audio_file", "wav_file", "wav_path", "sound_path", "recording_path", "audio"],
    "image_path": ["image_path", "image_file", "img_path", "photo_path", "frame_path", "image", "photo"],
    "raw_species_label": [
        "raw_species_label",
        "species_raw",
        "species",
        "taxon",
        "scientific_name",
        "common_name",
        "label",
        "ground_truth",
        "class_name",
    ],
    "source_split": ["source_split", "split", "dataset_split"],
    "source_license": ["source_license", "license", "license_code"],
    "source_url": ["source_url", "url", "uri", "source_uri"],
}

TABULAR_ACOUSTIC_KEYS = {
    "f_min_hz",
    "f_max_hz",
    "freq_low_hz",
    "freq_high_hz",
    "centroid_hz",
    "spectral_centroid",
    "duration_s",
    "snr_db",
    "ndsi",
    "aci",
    "spectral_entropy",
    "sharpness_score",
    "haze_fog_index",
    "exposure_score",
}


def _resolve_col_map(columns: list[str], custom_mapping: dict[str, str] | None = None) -> dict[str, str]:
    """Map actual input columns -> canonical field names."""
    col_lookup = {str(c).strip().lower(): str(c) for c in columns}
    resolved: dict[str, str] = {}

    if custom_mapping:
        for src_or_canon, tgt in custom_mapping.items():
            # Support both {canonical: source_col} and {source_col: canonical}
            if src_or_canon in DEFAULT_ALIASES and str(tgt).strip().lower() in col_lookup:
                resolved[src_or_canon] = col_lookup[str(tgt).strip().lower()]
            elif tgt in DEFAULT_ALIASES and str(src_or_canon).strip().lower() in col_lookup:
                resolved[tgt] = col_lookup[str(src_or_canon).strip().lower()]

    for canon, aliases in DEFAULT_ALIASES.items():
        if canon in resolved:
            continue
        for alias in aliases:
            if alias.lower() in col_lookup:
                resolved[canon] = col_lookup[alias.lower()]
                break
    return resolved


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (list, dict, tuple, set)):
        return False
    try:
        res = pd.isna(val)
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def _to_native_scalar(val: Any) -> Any:
    if isinstance(val, pd.Timestamp):
        return val.isoformat()
    if isinstance(val, np.generic):
        return val.item()
    return val


def _resolve_media_path(raw_val: Any, base_dir: Path | None) -> str | None:
    if _is_missing(raw_val):
        return None
    s = str(_to_native_scalar(raw_val)).strip()
    if not s or s.lower() in {"none", "null", "nan", "na"}:
        return None
    p = Path(s)
    if p.exists():
        return str(p.resolve())
    if base_dir is not None:
        cand = base_dir / s
        if cand.exists():
            return str(cand.resolve())
        matches = list(base_dir.rglob(p.name))
        if matches:
            return str(matches[0].resolve())
    return None


def load_tabular_file(path: Path) -> pd.DataFrame:
    """Load CSV, JSON, JSONL, or Parquet into a DataFrame."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return pd.DataFrame(rows)
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return pd.DataFrame(payload)
        if isinstance(payload, dict):
            for key in ("records", "rows", "observations", "data", "items"):
                if isinstance(payload.get(key), list):
                    return pd.DataFrame(payload[key])
            return pd.DataFrame([payload])
    raise ValueError(f"Unsupported tabular format: {path}")


def normalize_records(
    records: list[dict[str, Any]],
    source_split: str = "unlabelled",
    base_dir: Path | None = None,
    custom_mapping: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Normalize arbitrary dicts/tabular rows into canonical observation dicts."""
    if not records:
        return []
    df = pd.DataFrame(records)
    col_map = _resolve_col_map(list(df.columns), custom_mapping)
    mapped_cols = set(col_map.values())

    normalized: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        rec: dict[str, Any] = {
            "obs_id": None,
            "seq_id": None,
            "site_id": None,
            "captured_at": None,
            "elevation_m": None,
            "habitat": None,
            "lat": None,
            "lon": None,
            "audio_path": None,
            "image_path": None,
            "raw_species_label": None,
            "source_split": source_split,
            "source_license": "UNKNOWN",
            "source_url": None,
            "tabular_features": {},
        }
        for canon, src_col in col_map.items():
            val = row.get(src_col)
            if _is_missing(val):
                val = None
            else:
                val = _to_native_scalar(val)
            rec[canon] = val

        if not rec["obs_id"]:
            rec["obs_id"] = f"OBS-{uuid.uuid4().hex[:10].upper()}"
        else:
            rec["obs_id"] = str(rec["obs_id"]).strip()

        rec["audio_path"] = _resolve_media_path(rec.get("audio_path"), base_dir)
        rec["image_path"] = _resolve_media_path(rec.get("image_path"), base_dir)

        # Preserve acoustic/visual pre-extracted numeric or extra tabular attributes
        tab_feats: dict[str, Any] = {}
        for col in df.columns:
            if col in mapped_cols:
                continue
            val = row.get(col)
            if _is_missing(val):
                continue
            val = _to_native_scalar(val)
            key_l = str(col).strip().lower()
            if key_l in TABULAR_ACOUSTIC_KEYS or key_l.startswith("mfcc") or isinstance(val, (int, float, bool, str)):
                tab_feats[str(col)] = val
        rec["tabular_features"] = tab_feats
        normalized.append(rec)
    return normalized


def scan_folder_drop(
    folder: Path,
    source_split: str = "unlabelled",
    custom_mapping: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Ingest a folder containing optional metadata CSV/JSON/Parquet + raw media files."""
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    tabular_files = [
        p
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.suffix.lower() in {".csv", ".json", ".jsonl", ".parquet"}
    ]
    records: list[dict[str, Any]] = []
    referenced_media: set[str] = set()

    for tf in tabular_files:
        df = load_tabular_file(tf)
        if not df.empty:
            norm = normalize_records(
                df.to_dict(orient="records"),
                source_split=source_split,
                base_dir=folder,
                custom_mapping=custom_mapping,
            )
            for item in norm:
                if item.get("audio_path"):
                    referenced_media.add(str(Path(item["audio_path"]).resolve()))
                if item.get("image_path"):
                    referenced_media.add(str(Path(item["image_path"]).resolve()))
            records.extend(norm)

    # Also pair unreferenced media files sharing identical stem (e.g., site01_call.wav + site01_call.jpg)
    unreferenced_by_stem: dict[str, dict[str, Any]] = {}
    for fpath in sorted(folder.rglob("*")):
        if not fpath.is_file():
            continue
        ext = fpath.suffix.lower()
        resolved = str(fpath.resolve())
        if resolved in referenced_media:
            continue
        if ext not in AUDIO_EXTS and ext not in IMAGE_EXTS:
            continue
        stem_key = f"{fpath.parent.as_posix()}::{fpath.stem}"
        entry = unreferenced_by_stem.setdefault(
            stem_key,
            {
                "obs_id": f"OBS-{uuid.uuid5(uuid.NAMESPACE_URL, stem_key).hex[:10].upper()}",
                "site_id": fpath.parent.name if fpath.parent != folder else "DROP_SITE_01",
                "source_split": source_split,
                "audio_path": None,
                "image_path": None,
                "tabular_features": {},
            },
        )
        if ext in AUDIO_EXTS:
            entry["audio_path"] = resolved
        else:
            entry["image_path"] = resolved

    records.extend(unreferenced_by_stem.values())
    return records

