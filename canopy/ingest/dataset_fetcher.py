"""Keyless Western Ghats / Nilgiris public biodiversity data fetcher + stress generator."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import soundfile as sf
from PIL import Image

from canopy.config import MANIFESTS_DIR, RAW_DATA_DIR, STRESS_TEST_DIR
from canopy.db import transaction

USER_AGENT = "CANOPY-OS/1.0 (OotyHacks2026-Mission02-BiodiversityResearch)"

# Curated Western Ghats / Nilgiris Species Catalog (Real Taxonomy + Habitat Bounds)
# Held-out species (is_held_out=1) are strictly excluded from prototypes & training.
NILGIRIS_SPECIES_CATALOG: list[dict[str, Any]] = [
    {
        "taxon_id": "SP_NILGIRI_TAHR",
        "inat_taxon_id": 74772,
        "scientific_name": "Nilgiritragus hylocrius",
        "common_name": "Nilgiri Tahr",
        "taxonomic_order": "Artiodactyla",
        "taxonomic_family": "Bovidae",
        "taxonomic_genus": "Nilgiritragus",
        "elevation_min_m": 1200.0,
        "elevation_max_m": 2650.0,
        "habitats": ["Shola Grassland", "Montane Cliff", "High Altitude Meadow"],
        "diel_pattern": "DIURNAL",
        "acoustic_freq_low_hz": 200.0,
        "acoustic_freq_high_hz": 1800.0,
        "conservation_status": "EN",
        "is_held_out": 0,
    },
    {
        "taxon_id": "SP_LION_TAILED_MACAQUE",
        "inat_taxon_id": 43458,
        "scientific_name": "Macaca silenus",
        "common_name": "Lion-tailed Macaque",
        "taxonomic_order": "Primates",
        "taxonomic_family": "Cercopithecidae",
        "taxonomic_genus": "Macaca",
        "elevation_min_m": 400.0,
        "elevation_max_m": 1800.0,
        "habitats": ["Tropical Evergreen Forest", "Shola Montane Forest"],
        "diel_pattern": "DIURNAL",
        "acoustic_freq_low_hz": 400.0,
        "acoustic_freq_high_hz": 3200.0,
        "conservation_status": "EN",
        "is_held_out": 0,
    },
    {
        "taxon_id": "SP_NILGIRI_LANGUR",
        "inat_taxon_id": 43491,
        "scientific_name": "Semnopithecus johnii",
        "common_name": "Nilgiri Langur",
        "taxonomic_order": "Primates",
        "taxonomic_family": "Cercopithecidae",
        "taxonomic_genus": "Semnopithecus",
        "elevation_min_m": 700.0,
        "elevation_max_m": 2400.0,
        "habitats": ["Shola Montane Forest", "Evergreen Forest"],
        "diel_pattern": "DIURNAL",
        "acoustic_freq_low_hz": 220.0,
        "acoustic_freq_high_hz": 2100.0,
        "conservation_status": "VU",
        "is_held_out": 0,
    },
    {
        "taxon_id": "SP_MALABAR_GIANT_SQUIRREL",
        "inat_taxon_id": 46060,
        "scientific_name": "Ratufa indica",
        "common_name": "Malabar Giant Squirrel",
        "taxonomic_order": "Rodentia",
        "taxonomic_family": "Sciuridae",
        "taxonomic_genus": "Ratufa",
        "elevation_min_m": 200.0,
        "elevation_max_m": 1900.0,
        "habitats": ["Moist Deciduous Forest", "Evergreen Forest", "Shola Montane Forest"],
        "diel_pattern": "DIURNAL",
        "acoustic_freq_low_hz": 1200.0,
        "acoustic_freq_high_hz": 4800.0,
        "conservation_status": "LC",
        "is_held_out": 0,
    },
    {
        "taxon_id": "SP_INDIAN_GAUR",
        "inat_taxon_id": 74111,
        "scientific_name": "Bos gaurus",
        "common_name": "Indian Gaur",
        "taxonomic_order": "Artiodactyla",
        "taxonomic_family": "Bovidae",
        "taxonomic_genus": "Bos",
        "elevation_min_m": 150.0,
        "elevation_max_m": 2300.0,
        "habitats": ["Moist Deciduous Forest", "Shola Grassland", "Forest Buffer"],
        "diel_pattern": "CATHEMERAL",
        "acoustic_freq_low_hz": 120.0,
        "acoustic_freq_high_hz": 1100.0,
        "conservation_status": "VU",
        "is_held_out": 0,
    },
    {
        "taxon_id": "SP_SAMBAR_DEER",
        "inat_taxon_id": 42156,
        "scientific_name": "Rusa unicolor",
        "common_name": "Sambar Deer",
        "taxonomic_order": "Artiodactyla",
        "taxonomic_family": "Cervidae",
        "taxonomic_genus": "Rusa",
        "elevation_min_m": 100.0,
        "elevation_max_m": 2400.0,
        "habitats": ["Moist Deciduous Forest", "Shola Montane Forest", "Grassland Edge"],
        "diel_pattern": "CREPUSCULAR",
        "acoustic_freq_low_hz": 350.0,
        "acoustic_freq_high_hz": 2400.0,
        "conservation_status": "VU",
        "is_held_out": 0,
    },
    {
        "taxon_id": "SP_NILGIRI_LAUGHINGTHRUSH",
        "inat_taxon_id": 506704,
        "scientific_name": "Montecincla cachinnans",
        "common_name": "Nilgiri Laughingthrush",
        "taxonomic_order": "Passeriformes",
        "taxonomic_family": "Leiothrichidae",
        "taxonomic_genus": "Montecincla",
        "elevation_min_m": 1400.0,
        "elevation_max_m": 2600.0,
        "habitats": ["Shola Montane Forest", "Montane Scrub"],
        "diel_pattern": "DIURNAL",
        "acoustic_freq_low_hz": 1600.0,
        "acoustic_freq_high_hz": 6200.0,
        "conservation_status": "EN",
        "is_held_out": 0,
    },
    {
        "taxon_id": "SP_NILGIRI_FLYCATCHER",
        "inat_taxon_id": 12966,
        "scientific_name": "Eumyias albicaudatus",
        "common_name": "Nilgiri Flycatcher",
        "taxonomic_order": "Passeriformes",
        "taxonomic_family": "Muscicapidae",
        "taxonomic_genus": "Eumyias",
        "elevation_min_m": 1100.0,
        "elevation_max_m": 2500.0,
        "habitats": ["Shola Montane Forest", "Evergreen Forest"],
        "diel_pattern": "DIURNAL",
        "acoustic_freq_low_hz": 2400.0,
        "acoustic_freq_high_hz": 7800.0,
        "conservation_status": "NT",
        "is_held_out": 0,
    },
    {
        "taxon_id": "SP_INDIAN_PEAFOWL",
        "inat_taxon_id": 1086,
        "scientific_name": "Pavo cristatus",
        "common_name": "Indian Peafowl",
        "taxonomic_order": "Galliformes",
        "taxonomic_family": "Phasianidae",
        "taxonomic_genus": "Pavo",
        "elevation_min_m": 0.0,
        "elevation_max_m": 1350.0,
        "habitats": ["Dry Deciduous Forest", "Lowland Scrub", "Agricultural Edge"],
        "diel_pattern": "DIURNAL",
        "acoustic_freq_low_hz": 900.0,
        "acoustic_freq_high_hz": 4200.0,
        "conservation_status": "LC",
        "is_held_out": 0,
    },
    {
        "taxon_id": "SP_MALABAR_WHISTLING_THRUSH",
        "inat_taxon_id": 13008,
        "scientific_name": "Myophonus horsfieldii",
        "common_name": "Malabar Whistling Thrush",
        "taxonomic_order": "Passeriformes",
        "taxonomic_family": "Muscicapidae",
        "taxonomic_genus": "Myophonus",
        "elevation_min_m": 500.0,
        "elevation_max_m": 2300.0,
        "habitats": ["Montane Stream", "Shola Montane Forest", "Evergreen Forest"],
        "diel_pattern": "DIURNAL",
        "acoustic_freq_low_hz": 1400.0,
        "acoustic_freq_high_hz": 5500.0,
        "conservation_status": "LC",
        "is_held_out": 0,
    },
    # --- HELD-OUT UNSEEN SPECIES (NEVER INCLUDED IN KNOWN BANK OR TRAINING) ---
    {
        "taxon_id": "SP_HELD_BUSH_FROG",
        "inat_taxon_id": 67063,
        "scientific_name": "Raorchestes signatus",
        "common_name": "Cross-backed Bush Frog",
        "taxonomic_order": "Anura",
        "taxonomic_family": "Rhacophoridae",
        "taxonomic_genus": "Raorchestes",
        "elevation_min_m": 1700.0,
        "elevation_max_m": 2500.0,
        "habitats": ["Shola Montane Forest", "Montane Understory"],
        "diel_pattern": "NOCTURNAL",
        "acoustic_freq_low_hz": 2000.0,
        "acoustic_freq_high_hz": 4400.0,
        "conservation_status": "EN",
        "is_held_out": 1,
    },
    {
        "taxon_id": "SP_HELD_NILGIRI_MARTEN",
        "inat_taxon_id": 41796,
        "scientific_name": "Martes gwatkinsii",
        "common_name": "Nilgiri Marten",
        "taxonomic_order": "Carnivora",
        "taxonomic_family": "Mustelidae",
        "taxonomic_genus": "Martes",
        "elevation_min_m": 1200.0,
        "elevation_max_m": 2550.0,
        "habitats": ["Shola Montane Forest", "High Altitude Canopy"],
        "diel_pattern": "DIURNAL",
        "acoustic_freq_low_hz": 600.0,
        "acoustic_freq_high_hz": 3100.0,
        "conservation_status": "VU",
        "is_held_out": 1,
    },
    {
        "taxon_id": "SP_HELD_NILGIRI_PIPIT",
        "inat_taxon_id": 13726,
        "scientific_name": "Anthus nilghiriensis",
        "common_name": "Nilgiri Pipit",
        "taxonomic_order": "Passeriformes",
        "taxonomic_family": "Motacillidae",
        "taxonomic_genus": "Anthus",
        "elevation_min_m": 1500.0,
        "elevation_max_m": 2650.0,
        "habitats": ["Shola Grassland", "High Altitude Meadow"],
        "diel_pattern": "DIURNAL",
        "acoustic_freq_low_hz": 2800.0,
        "acoustic_freq_high_hz": 7500.0,
        "conservation_status": "VU",
        "is_held_out": 1,
    },
    {
        "taxon_id": "SP_HELD_NIGHT_FROG",
        "inat_taxon_id": 131238,
        "scientific_name": "Nyctibatrachus major",
        "common_name": "Malabar Night Frog",
        "taxonomic_order": "Anura",
        "taxonomic_family": "Nyctibatrachidae",
        "taxonomic_genus": "Nyctibatrachus",
        "elevation_min_m": 800.0,
        "elevation_max_m": 2100.0,
        "habitats": ["Montane Stream", "Evergreen Forest"],
        "diel_pattern": "NOCTURNAL",
        "acoustic_freq_low_hz": 900.0,
        "acoustic_freq_high_hz": 2600.0,
        "conservation_status": "VU",
        "is_held_out": 1,
    },
]

NILGIRIS_SITES: list[dict[str, Any]] = [
    {"site_id": "NILGIRI_S01", "site_name": "Mukurthi Upper Shola", "elevation_m": 2250.0, "habitat": "Shola Grassland", "lat": 11.351, "lon": 76.512, "zone_type": "CORE_PROTECTED"},
    {"site_id": "NILGIRI_S02", "site_name": "Upper Bhavani Stream", "elevation_m": 2080.0, "habitat": "Shola Montane Forest", "lat": 11.239, "lon": 76.548, "zone_type": "CORE_PROTECTED"},
    {"site_id": "NILGIRI_S03", "site_name": "Avalanche Ridge", "elevation_m": 1960.0, "habitat": "Shola Montane Forest", "lat": 11.318, "lon": 76.591, "zone_type": "SHOLA_GRASSLAND"},
    {"site_id": "NILGIRI_S04", "site_name": "Coonoor Slope Canopy", "elevation_m": 1480.0, "habitat": "Evergreen Forest", "lat": 11.344, "lon": 76.785, "zone_type": "FOREST_BUFFER"},
    {"site_id": "NILGIRI_S05", "site_name": "Mudumalai Foothills", "elevation_m": 920.0, "habitat": "Moist Deciduous Forest", "lat": 11.588, "lon": 76.564, "zone_type": "FOREST_BUFFER"},
    {"site_id": "NILGIRI_S06", "site_name": "Moyar Valley Edge", "elevation_m": 580.0, "habitat": "Dry Deciduous Forest", "lat": 11.572, "lon": 76.824, "zone_type": "EDGE_CORRIDOR"},
]


def seed_sites_and_species_catalog(db_path: Path | None = None) -> None:
    """Insert Nilgiri sensor sites and taxonomic catalog into SQLite cleanly."""
    with transaction(db_path) as conn:
        for site in NILGIRIS_SITES:
            conn.execute(
                """
                INSERT OR REPLACE INTO site_baselines (site_id, site_name, elevation_m, habitat, lat, lon, zone_type)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    site["site_id"],
                    site["site_name"],
                    site["elevation_m"],
                    site["habitat"],
                    site["lat"],
                    site["lon"],
                    site["zone_type"],
                ),
            )
        for sp in NILGIRIS_SPECIES_CATALOG:
            conn.execute(
                """
                INSERT OR IGNORE INTO species_reference (
                    taxon_id, scientific_name, common_name, taxonomic_order, taxonomic_family,
                    taxonomic_genus, elevation_min_m, elevation_max_m, habitats_json, diel_pattern,
                    acoustic_freq_low_hz, acoustic_freq_high_hz, conservation_status,
                    source_origin, is_held_out
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'inat_curated_reference', ?)
                """,
                (
                    sp["taxon_id"],
                    sp["scientific_name"],
                    sp["common_name"],
                    sp["taxonomic_order"],
                    sp["taxonomic_family"],
                    sp["taxonomic_genus"],
                    sp["elevation_min_m"],
                    sp["elevation_max_m"],
                    json.dumps(sp["habitats"]),
                    sp["diel_pattern"],
                    sp["acoustic_freq_low_hz"],
                    sp["acoustic_freq_high_hz"],
                    sp["conservation_status"],
                    sp["is_held_out"],
                ),
            )


def fetch_inat_media_for_catalog(
    max_photos_per_species: int = 3,
    max_sounds_wg: int = 24,
) -> dict[str, Any]:
    """
    Fetch real Research-Grade CC wildlife photos & sounds from keyless iNaturalist API v1
    (Western Ghats place_id=53229 / Nilgiris place_id=100697), replacing 'square.' -> 'medium.'.
    Saves transparent manifest JSON in data/manifests/inat_manifest.json.
    """
    headers = {"User-Agent": USER_AGENT}
    photos_dir = RAW_DATA_DIR / "photos"
    sounds_dir = RAW_DATA_DIR / "audio"
    photos_dir.mkdir(parents=True, exist_ok=True)
    sounds_dir.mkdir(parents=True, exist_ok=True)

    manifest_items: list[dict[str, Any]] = []

    with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as client:
        for sp in NILGIRIS_SPECIES_CATALOG:
            tid = sp["inat_taxon_id"]
            url = "https://api.inaturalist.org/v1/observations"
            params = {
                "taxon_id": tid,
                "photos": "true",
                "quality_grade": "research",
                "photo_license": "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa",
                "per_page": max_photos_per_species * 2,
                "order_by": "votes",
            }
            try:
                resp = client.get(url, params=params)
                resp.raise_for_status()
                obs_list = resp.json().get("results", [])
                count = 0
                for obs in obs_list:
                    if count >= max_photos_per_species:
                        break
                    photos = obs.get("photos") or []
                    if not photos:
                        continue
                    raw_u = photos[0].get("url", "")
                    if not raw_u:
                        continue
                    # Replace square. thumbnail with medium. (500px) per verified iNat API behavior
                    med_u = raw_u.replace("square.", "medium.")
                    ext = ".png" if ".png" in med_u.lower() else ".jpg"
                    out_file = photos_dir / f"{sp['taxon_id']}_{obs['id']}{ext}"
                    if not out_file.exists():
                        img_r = client.get(med_u)
                        img_r.raise_for_status()
                        out_file.write_bytes(img_r.content)
                    loc_str = obs.get("location") or ""
                    lat, lon = None, None
                    if "," in loc_str:
                        try:
                            lat, lon = [float(x) for x in loc_str.split(",")[:2]]
                        except ValueError:
                            pass
                    manifest_items.append(
                        {
                            "obs_id": f"INAT-IMG-{obs['id']}",
                            "taxon_id": sp["taxon_id"],
                            "scientific_name": sp["scientific_name"],
                            "common_name": sp["common_name"],
                            "is_held_out": sp["is_held_out"],
                            "image_path": str(out_file.resolve()),
                            "audio_path": None,
                            "captured_at": obs.get("time_observed_at") or obs.get("observed_on"),
                            "lat": lat,
                            "lon": lon,
                            "source_license": photos[0].get("license_code") or "cc-by",
                            "source_url": obs.get("uri") or f"https://www.inaturalist.org/observations/{obs['id']}",
                            "source_split": "field",
                        }
                    )
                    count += 1
                time.sleep(0.35)
            except Exception as exc:
                manifest_items.append({"error": str(exc), "taxon_id": sp["taxon_id"], "kind": "photo_fetch"})

        # Fetch real Western Ghats bird/amphibian sounds from iNaturalist (place_id=53229)
        try:
            s_resp = client.get(
                "https://api.inaturalist.org/v1/observations",
                params={
                    "place_id": 53229,
                    "sounds": "true",
                    "quality_grade": "research",
                    "iconic_taxa": "Aves,Amphibia,Mammalia",
                    "sound_license": "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa",
                    "per_page": max_sounds_wg,
                },
            )
            s_resp.raise_for_status()
            for obs in s_resp.json().get("results", []):
                sounds = obs.get("sounds") or []
                if not sounds:
                    continue
                f_url = sounds[0].get("file_url")
                if not f_url:
                    continue
                ct = (sounds[0].get("file_content_type") or "").lower()
                ext = ".wav" if "wav" in ct else (".m4a" if "mp4" in ct or "m4a" in ct else ".mp3")
                out_aud = sounds_dir / f"WG_AUD_{obs['id']}{ext}"
                if not out_aud.exists():
                    ar = client.get(f_url)
                    ar.raise_for_status()
                    out_aud.write_bytes(ar.content)
                taxon = obs.get("taxon") or {}
                manifest_items.append(
                    {
                        "obs_id": f"INAT-AUD-{obs['id']}",
                        "scientific_name": taxon.get("name"),
                        "common_name": taxon.get("preferred_common_name"),
                        "is_held_out": 0,
                        "image_path": None,
                        "audio_path": str(out_aud.resolve()),
                        "captured_at": obs.get("time_observed_at") or obs.get("observed_on"),
                        "source_license": sounds[0].get("license_code") or "cc-by",
                        "source_url": obs.get("uri") or f"https://www.inaturalist.org/observations/{obs['id']}",
                        "source_split": "field",
                    }
                )
                time.sleep(0.25)
        except Exception as exc:
            manifest_items.append({"error": str(exc), "kind": "sound_fetch"})

    manifest_path = MANIFESTS_DIR / "inat_manifest.json"
    manifest_path.write_text(json.dumps(manifest_items, indent=2), encoding="utf-8")
    return {"manifest_path": str(manifest_path), "records_logged": len(manifest_items)}


def generate_controlled_stress_suite(base_image_path: Path | None = None) -> list[dict[str, Any]]:
    """
    Generate deterministically labeled [SYNTHETIC] acoustic + visual stress fixtures
    strictly in data/stress_test/ for reproducible unit/benchmark/demo verification.
    """
    STRESS_TEST_DIR.mkdir(parents=True, exist_ok=True)
    sr = 44100
    dur = 4.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(2026)

    # 1. Overlapping Frog (LOW band 550Hz pulsed) + Bird (MID/HIGH FM chirp 3400-5200Hz)
    frog_pulse = ((np.sin(2 * np.pi * 6.0 * t) > 0.2).astype(np.float32)) * np.sin(2 * np.pi * 620.0 * t)
    bird_env = ((t > 0.8) & (t < 3.2)).astype(np.float32)
    bird_chirp = bird_env * np.sin(2 * np.pi * (3800.0 * t + 350.0 * np.sin(2 * np.pi * 4.5 * t) / (2 * np.pi * 4.5)))
    overlap_wav = (0.45 * frog_pulse + 0.45 * bird_chirp + 0.015 * rng.normal(size=t.size)).astype(np.float32)
    overlap_path = STRESS_TEST_DIR / "stress_overlap_frog_bird.wav"
    sf.write(str(overlap_path), overlap_wav, sr)

    # 2. Wind/Rain Abiotic Noise Decoy (low-frequency rumble + flat broadband white/pink rain)
    b_wind = np.cumsum(rng.normal(scale=0.04, size=t.size)).astype(np.float32)
    b_wind = b_wind / (np.max(np.abs(b_wind)) + 1e-6) * 0.45
    rain = rng.normal(scale=0.08, size=t.size).astype(np.float32)
    noise_wav = np.clip(b_wind + rain, -0.95, 0.95)
    noise_path = STRESS_TEST_DIR / "stress_wind_rain_noise.wav"
    sf.write(str(noise_path), noise_wav, sr)

    # 3. Unknown Mystery Nocturnal Amphibian Call (crisp harmonic trill at 2850 Hz)
    call_gate = (np.sin(2 * np.pi * 3.0 * t) > 0.35).astype(np.float32)
    mystery_wav = call_gate * (0.55 * np.sin(2 * np.pi * 2850.0 * t) + 0.25 * np.sin(2 * np.pi * 5700.0 * t))
    mystery_wav = (mystery_wav + 0.01 * rng.normal(size=t.size)).astype(np.float32)
    mystery_path = STRESS_TEST_DIR / "stress_unknown_amphibian.wav"
    sf.write(str(mystery_path), mystery_wav, sr)

    # 4. Misty/Fogged + Blurred Camera Image (from real photo if available, else synthetic wildlife silhouette)
    if base_image_path and base_image_path.exists():
        img = np.asarray(Image.open(base_image_path).convert("RGB"), dtype=np.uint8)
    else:
        img = np.full((360, 480, 3), [36, 62, 44], dtype=np.uint8)
        cv2.ellipse(img, (240, 210), (95, 58), -12, 0, 360, (125, 92, 62), -1)
        cv2.circle(img, (325, 165), 34, (135, 100, 68), -1)

    blurred = cv2.GaussianBlur(img, (15, 15), 4.5).astype(np.float32) / 255.0
    haze_t = 0.35
    fogged = np.clip(blurred * haze_t + 0.88 * (1.0 - haze_t), 0.0, 1.0)
    fog_path = STRESS_TEST_DIR / "stress_foggy_blurred_cam.jpg"
    Image.fromarray((fogged * 255.0).astype(np.uint8)).save(fog_path, quality=90)

    # 5. Blank Static Forest Foliage Frame (no animal)
    blank = np.full((320, 420, 3), [38, 55, 36], dtype=np.uint8)
    blank = np.clip(blank.astype(np.int16) + rng.integers(-6, 7, size=blank.shape), 0, 255).astype(np.uint8)
    blank_path = STRESS_TEST_DIR / "stress_blank_foliage.jpg"
    Image.fromarray(blank).save(blank_path, quality=90)

    return [
        {"obs_id": "STRESS-OVERLAP-01", "audio_path": str(overlap_path), "image_path": None, "site_id": "NILGIRI_S02", "elevation_m": 2080.0, "habitat": "Shola Montane Forest", "captured_hour": 6, "source_split": "stress", "expected_gate": "UNFAMILIAR_BIOLOGICAL"},
        {"obs_id": "STRESS-NOISE-01", "audio_path": str(noise_path), "image_path": str(blank_path), "site_id": "NILGIRI_S03", "elevation_m": 1960.0, "habitat": "Shola Montane Forest", "captured_hour": 14, "source_split": "stress", "expected_gate": "NOISE_ARTEFACT"},
        {"obs_id": "STRESS-MYSTERY-01", "audio_path": str(mystery_path), "image_path": None, "site_id": "NILGIRI_S02", "elevation_m": 2080.0, "habitat": "Shola Montane Forest", "captured_hour": 22, "source_split": "stress", "expected_gate": "UNFAMILIAR_BIOLOGICAL"},
        {"obs_id": "STRESS-FOGGY-01", "audio_path": str(mystery_path), "image_path": str(fog_path), "site_id": "NILGIRI_S01", "elevation_m": 2250.0, "habitat": "Shola Grassland", "captured_hour": 21, "source_split": "stress", "expected_gate": "UNFAMILIAR_BIOLOGICAL"},
    ]

