"""Seed SQLite DB with real iNaturalist media, controlled stress scenarios & benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from canopy.config import DATA_DIR, DOCS_DIR, MANIFESTS_DIR
from canopy.db import get_connection, init_db, transaction
from canopy.eval.benchmark import run_benchmark
from canopy.ingest.cleaner import clean_and_integrate_records
from canopy.ingest.dataset_fetcher import (
    NILGIRIS_SITES,
    NILGIRIS_SPECIES_CATALOG,
    fetch_inat_media_for_catalog,
    generate_controlled_stress_suite,
    seed_sites_and_species_catalog,
)
from canopy.pipeline import analyze_observation, ensure_default_taxonomic_anchors, recluster_observations


def write_dataset_card(inat_items: list[dict[str, Any]], stress_items: list[dict[str, Any]], clean_stats: dict[str, int]) -> None:
    conn = get_connection()
    split_counts: dict[str, dict[str, int]] = {}
    for split in ("field", "stress", "unlabelled"):
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN image_path IS NOT NULL THEN 1 ELSE 0 END) AS imgs,
                SUM(CASE WHEN audio_path IS NOT NULL THEN 1 ELSE 0 END) AS auds
            FROM observations
            WHERE source_split = ? AND is_duplicate = 0
            """,
            (split,),
        ).fetchone()
        split_counts[split] = {
            "total": int(row["total"] or 0),
            "imgs": int(row["imgs"] or 0),
            "auds": int(row["auds"] or 0),
        }

    real_imgs = split_counts["field"]["imgs"] or sum(1 for r in inat_items if r.get("image_path"))
    real_auds = split_counts["field"]["auds"] or sum(1 for r in inat_items if r.get("audio_path"))
    stress_imgs = split_counts["stress"]["imgs"] if split_counts["stress"]["total"] else sum(1 for r in stress_items if r.get("image_path"))
    stress_auds = split_counts["stress"]["auds"] if split_counts["stress"]["total"] else sum(1 for r in stress_items if r.get("audio_path"))
    unlab_imgs = split_counts["unlabelled"]["imgs"]
    unlab_auds = split_counts["unlabelled"]["auds"]
    unlab_total = split_counts["unlabelled"]["total"]

    held_names = [s["scientific_name"] for s in NILGIRIS_SPECIES_CATALOG if s["is_held_out"] == 1]
    known_names = [s["scientific_name"] for s in NILGIRIS_SPECIES_CATALOG if s["is_held_out"] == 0]

    md = (
        "# CANOPY-OS Dataset Card & Provenance\n\n"
        "## 1. Transparent Data Splits & Provenance\n"
        "| Source Split | Origin & License | Image Count | Audio Count | Notes |\n"
        "| :--- | :--- | :---: | :---: | :--- |\n"
        f"| **Real Biodiversity Field Media** | iNaturalist Research-Grade API v1 (CC-BY / CC0 / CC-BY-NC) | {real_imgs} | {real_auds} | Western Ghats (`place_id=53229`) & Nilgiris catalog taxa |\n"
        f"| **Controlled Stress Test (`[SYNTHETIC]`)** | Deterministic DSP / Dark-Channel / Gaussian Blur Fixtures | {stress_imgs} | {stress_auds} | Explicitly tagged `source_split=stress`; excluded from clean accuracy |\n"
        f"| **Unlabelled Discovery Split** | Synthetic unlabelled replicates (`{unlab_total}` rows) | {unlab_imgs} | {unlab_auds} | Tagged `source_split=unlabelled` for UMAP + HDBSCAN discovery |\n\n"
        "## 2. Open-Set Isolation Policy\n"
        f"- **Known Reference Species (`is_held_out=0`, {len(known_names)}):** {', '.join(known_names)}\n"
        f"- **Held-Out Unseen Species (`is_held_out=1`, {len(held_names)}):** {', '.join(held_names)} *(strictly excluded from prototypes & Adaption training)*\n\n"
        "## 3. Cleaning & Integration Audit\n"
        f"- **Total Records Ingested:** `{clean_stats.get('rows_ingested', 0)}`\n"
        f"- **Missing Metadata Imputed (flagged in `imputed_fields_json`):** `{clean_stats.get('missing_imputed_count', 0)}`\n"
        f"- **Duplicates Collapsed (`SHA-256` / `dHash` / `MFCC`):** `{clean_stats.get('duplicates_collapsed', 0)}`\n"
        f"- **Taxonomic Synonyms Canonicalized:** `{clean_stats.get('synonyms_canonicalized', 0)}`\n"
    )
    (DOCS_DIR / "DATASET_CARD.md").write_text(md, encoding="utf-8")


def main(skip_fetch: bool = False) -> None:
    init_db()
    seed_sites_and_species_catalog()
    ensure_default_taxonomic_anchors()

    manifest_path = MANIFESTS_DIR / "inat_manifest.json"
    if not skip_fetch and not manifest_path.exists():
        print("[seed_demo] Fetching real iNaturalist Research-Grade photos & sounds...")
        fetch_inat_media_for_catalog(max_photos_per_species=2, max_sounds_wg=12)

    inat_items: list[dict[str, Any]] = []
    if manifest_path.exists():
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for idx, m in enumerate(raw_manifest):
            if "error" in m:
                continue
            site = NILGIRIS_SITES[idx % len(NILGIRIS_SITES)]
            inat_items.append(
                {
                    "obs_id": m["obs_id"],
                    "site_id": site["site_id"],
                    "captured_at": m.get("captured_at"),
                    "elevation_m": site["elevation_m"],
                    "habitat": site["habitat"],
                    "lat": m.get("lat") or site["lat"],
                    "lon": m.get("lon") or site["lon"],
                    "audio_path": m.get("audio_path"),
                    "image_path": m.get("image_path"),
                    "raw_species_label": m.get("scientific_name"),
                    "source_split": "field",
                    "source_license": m.get("source_license") or "cc-by",
                    "source_url": m.get("source_url"),
                }
            )

    first_img = next((Path(x["image_path"]) for x in inat_items if x.get("image_path") and Path(x["image_path"]).exists()), None)
    stress_items = generate_controlled_stress_suite(base_image_path=first_img)

    # Add distinct synthetic unlabelled unknown replicates for UMAP + HDBSCAN + cross-modal linking
    import cv2
    import numpy as np
    import soundfile as sf
    from PIL import Image
    from canopy.config import STRESS_TEST_DIR

    sr_m = 44100
    t_m = np.linspace(0.0, 4.0, sr_m * 4, endpoint=False, dtype=np.float32)
    rng_m = np.random.default_rng(777)
    gate_m = (np.sin(2 * np.pi * 3.0 * t_m) > 0.35).astype(np.float32)
    aud2 = gate_m * (0.52 * np.sin(2 * np.pi * 2820.0 * t_m) + 0.24 * np.sin(2 * np.pi * 5640.0 * t_m)) + 0.012 * rng_m.normal(size=t_m.size)
    aud3 = gate_m * (0.54 * np.sin(2 * np.pi * 2880.0 * t_m) + 0.26 * np.sin(2 * np.pi * 5760.0 * t_m)) + 0.014 * rng_m.normal(size=t_m.size)
    aud2_p = STRESS_TEST_DIR / "disc_mystery_aud2.wav"
    aud3_p = STRESS_TEST_DIR / "disc_mystery_aud3.wav"
    sf.write(str(aud2_p), aud2.astype(np.float32), sr_m)
    sf.write(str(aud3_p), aud3.astype(np.float32), sr_m)

    # Distinct unseen nocturnal amphibian silhouettes paired at the same site/time window
    base_held = next((Path(x["image_path"]) for x in inat_items if x.get("image_path") and "MARTEN" in str(x["image_path"]).upper()), None)
    vis_paths: list[Path] = []
    for k, shift in enumerate((0, 12, -10), start=4):
        vp = STRESS_TEST_DIR / f"disc_mystery_vis{k}.jpg"
        if base_held and base_held.exists():
            arr = np.asarray(Image.open(base_held).convert("RGB"), dtype=np.uint8)
            arr = np.roll(arr, shift=shift, axis=1)
        else:
            arr = np.full((360, 480, 3), [30, 52, 38], dtype=np.uint8)
            cv2.ellipse(arr, (240 + shift, 190), (88, 52), -8, 0, 360, (140, 102, 68), -1)
        Image.fromarray(arr).save(vp, quality=92)
        vis_paths.append(vp)

    extra_unknowns = [
        {"obs_id": "DISC-MYSTERY-02", "audio_path": str(aud2_p), "site_id": "NILGIRI_S02", "elevation_m": 2080.0, "habitat": "Shola Montane Forest", "captured_at": "2026-12-19T22:18:00Z", "captured_hour": 22, "source_split": "unlabelled"},
        {"obs_id": "DISC-MYSTERY-03", "audio_path": str(aud3_p), "site_id": "NILGIRI_S02", "elevation_m": 2080.0, "habitat": "Shola Montane Forest", "captured_at": "2026-12-19T22:25:00Z", "captured_hour": 22, "source_split": "unlabelled"},
        {"obs_id": "DISC-MYSTERY-04", "image_path": str(vis_paths[0]), "site_id": "NILGIRI_S02", "elevation_m": 2080.0, "habitat": "Shola Montane Forest", "captured_at": "2026-12-19T22:19:00Z", "captured_hour": 22, "source_split": "unlabelled"},
        {"obs_id": "DISC-MYSTERY-05", "image_path": str(vis_paths[1]), "site_id": "NILGIRI_S02", "elevation_m": 2080.0, "habitat": "Shola Montane Forest", "captured_at": "2026-12-19T22:26:00Z", "captured_hour": 22, "source_split": "unlabelled"},
        {"obs_id": "DISC-MYSTERY-06", "image_path": str(vis_paths[2]), "site_id": "NILGIRI_S01", "elevation_m": 2250.0, "habitat": "Shola Grassland", "captured_at": "2026-12-19T22:32:00Z", "captured_hour": 22, "source_split": "unlabelled"},
    ]

    all_records = inat_items + stress_items + extra_unknowns
    cleaned, clean_stats = clean_and_integrate_records(all_records)

    with transaction() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO ingest_batches (
                batch_id, source_name, source_split, rows_ingested, rows_cleaned,
                missing_imputed_count, duplicates_collapsed, synonyms_canonicalized, conflicts_flagged, cleaning_log_json
            ) VALUES ('BATCH-SEED-01', 'iNaturalist + Controlled Stress Seed', 'field', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_stats["rows_ingested"],
                clean_stats["rows_cleaned"],
                clean_stats["missing_imputed_count"],
                clean_stats["duplicates_collapsed"],
                clean_stats["synonyms_canonicalized"],
                clean_stats["conflicts_flagged"],
                json.dumps(clean_stats),
            ),
        )

    processed: list[dict[str, Any]] = []
    for rec in cleaned:
        if rec.get("is_duplicate"):
            continue
        try:
            det = analyze_observation(rec, persist=True, generate_visuals=True)
            processed.append(det)
        except Exception as exc:
            print(f"[warn] Skipping {rec['obs_id']}: {exc}")

    recluster_res = recluster_observations(run_ssl_adaptation=False, min_cluster_size=2)
    print(f"[seed_demo] Recluster: {recluster_res}")

    # Pick deterministic 1-click demo scenarios
    known_det = next((d for d in processed if d["gate_status"] == "KNOWN_SPECIES"), processed[0] if processed else None)
    demo_defs = [
        ("DEMO_KNOWN", "Clean Wildlife Observation", "Verified known Nilgiris species via BioCLIP & ecological match", known_det["obs_id"] if known_det else "STRESS-OVERLAP-01", "KNOWN_SPECIES", 1),
        ("DEMO_OVERLAP", "Overlapping Frog + Bird Call", "Multi-band segmentation isolating simultaneous vocalizations", "STRESS-OVERLAP-01", "UNFAMILIAR_BIOLOGICAL", 2),
        ("DEMO_FOGGY", "Misty Camera + Crisp Call", "Asymmetric degradation: haze drops alpha_v while audio drives adjudication", "STRESS-FOGGY-01", "UNFAMILIAR_BIOLOGICAL", 3),
        ("DEMO_MYSTERY", "Unknown Amphibian Backoff", "Never guesses a known species; climbs Tree-of-Life taxonomic anchors", "STRESS-MYSTERY-01", "UNFAMILIAR_BIOLOGICAL", 4),
        ("DEMO_NOISE", "Wind & Rain Noise Decoy", "Negative NDSI & blank frame rejected cleanly as NOISE_ARTEFACT", "STRESS-NOISE-01", "NOISE_ARTEFACT", 5),
    ]
    with transaction() as conn:
        for sid, label, desc, oid, gate, order in demo_defs:
            exists = conn.execute("SELECT 1 FROM observations WHERE obs_id = ?", (oid,)).fetchone()
            if exists:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO demo_scenarios (scenario_id, pill_label, short_description, obs_id, expected_gate, display_order, is_active)
                    VALUES (?, ?, ?, ?, ?, ?, 1)
                    """,
                    (sid, label, desc, oid, gate, order),
                )

    write_dataset_card(inat_items, stress_items, clean_stats)
    bench = run_benchmark(eval_scope="PHASE1_VALIDATION", include_stress_ablation=True)
    print(f"[seed_demo] Benchmark complete: {bench['eval_id']}, processed={len(processed)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-fetch", action="store_true")
    args = parser.parse_args()
    main(skip_fetch=args.skip_fetch)

