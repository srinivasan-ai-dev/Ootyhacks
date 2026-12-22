"""Shared pytest fixtures using isolated temporary SQLite databases."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ["CANOPY_OFFLINE_MODE"] = "1"

from canopy.db import close_thread_connections, init_db
from canopy.ingest.dataset_fetcher import seed_sites_and_species_catalog


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_canopy.db"
    init_db(db_file)
    seed_sites_and_species_catalog(db_file)
    yield db_file
    close_thread_connections()

