"""CANOPY-OS: Taxonomic-Backoff Multimodal Biodiversity Discovery Platform."""

from __future__ import annotations

import os

# Pin BLAS/OpenMP/Numba threads to physical core count on 8-logical-core CPU hosts
for _env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "4")

__version__ = "1.0.0"

