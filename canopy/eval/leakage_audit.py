"""Automated pre-benchmark train/test/open-set leakage firewall."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from canopy.config import ADAPTION_WORK_DIR
from canopy.db import get_connection
from canopy.ingest.cleaner import canonicalize_taxon


def audit_no_leakage(db_path: Path | None = None) -> dict[str, Any]:
    """
    Verify zero data leakage across known prototypes, held-out unseen species,
    test splits, content hashes, and Adaption SFT training files.
    """
    conn = get_connection(db_path)

    known_rows = conn.execute("SELECT taxon_id, scientific_name, common_name FROM species_reference WHERE is_held_out = 0").fetchall()
    held_rows = conn.execute("SELECT taxon_id, scientific_name, common_name FROM species_reference WHERE is_held_out = 1").fetchall()

    known_names = {
        canonicalize_taxon(r["scientific_name"]) or str(r["scientific_name"]).lower()
        for r in known_rows
    }
    held_names = {
        canonicalize_taxon(r["scientific_name"]) or str(r["scientific_name"]).lower()
        for r in held_rows
    }
    species_overlap = sorted(known_names & held_names)

    # Check SFT training file does not contain held-out species names
    sft_leaks = 0
    sft_file = ADAPTION_WORK_DIR / "canopy_sft_upload.jsonl"
    if sft_file.exists() and held_rows:
        held_terms = set()
        for r in held_rows:
            held_terms.add(str(r["scientific_name"]).lower())
            held_terms.add(str(r["common_name"]).lower())
        for line in sft_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            low = line.lower()
            if any(t in low for t in held_terms if t):
                sft_leaks += 1

    # Check duplicate content hashes across splits (field vs stress/midnight_drop)
    field_hashes = {
        r["dedup_hash"]
        for r in conn.execute("SELECT dedup_hash FROM observations WHERE source_split = 'field' AND is_duplicate = 0").fetchall()
    }
    stress_hashes = {
        r["dedup_hash"]
        for r in conn.execute("SELECT dedup_hash FROM observations WHERE source_split IN ('stress', 'midnight_drop') AND is_duplicate = 0").fetchall()
    }
    cross_hash_overlap = len(field_hashes & stress_hashes)

    passed = (len(species_overlap) == 0) and (sft_leaks == 0) and (cross_hash_overlap == 0)
    return {
        "passed": passed,
        "known_species_count": len(known_rows),
        "held_out_species_count": len(held_rows),
        "species_overlap": species_overlap,
        "sft_heldout_leaks": sft_leaks,
        "cross_split_hash_overlap": cross_hash_overlap,
    }

