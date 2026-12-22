"""Automated pre-pack audit + GitHub/Google Drive submission packager."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from canopy.config import ADAPTION_RECEIPTS_DIR, DATA_DIR, DB_PATH, DOCS_DIR, MODELS_CACHE_DIR, ROOT_DIR

SECRET_REGEX = re.compile(r"pt_live_[A-Za-z0-9_\-]{16,}")


def check_no_leaked_secrets(paths: list[Path]) -> list[str]:
    hits: list[str] = []
    for base in paths:
        if not base.exists():
            continue
        files = [base] if base.is_file() else [p for p in base.rglob("*") if p.is_file()]
        for f in files:
            if f.name == ".env" or (f.name.startswith(".env.") and f.name != ".env.example"):
                hits.append(f"Forbidden secret file staged: {f}")
                continue
            if f.suffix.lower() in {".py", ".ts", ".tsx", ".js", ".mjs", ".cjs", ".html", ".md", ".json", ".csv", ".txt", ".yml", ".yaml", ".example"}:
                txt = f.read_text(encoding="utf-8", errors="ignore")
                for m in SECRET_REGEX.finditer(txt):
                    if f.name == ".env.example" and m.group(0).lower().startswith("pt_live_your_"):
                        continue
                    hits.append(f"Live Adaption API key detected inside {f}")
                    break
    return hits


def run_pytest_gate() -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
    )
    out = proc.stdout + "\n" + proc.stderr
    return proc.returncode == 0, out.strip()


def run_frontend_build_gate() -> tuple[bool, str]:
    fe_dir = ROOT_DIR / "frontend"
    if not (fe_dir / "package.json").exists():
        return False, "frontend/package.json missing"
    proc = subprocess.run(
        "npm run build",
        cwd=str(fe_dir),
        shell=True,
        capture_output=True,
        text=True,
    )
    out = proc.stdout + "\n" + proc.stderr
    return proc.returncode == 0, out.strip()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _backup_sqlite(src_path: Path, dst_path: Path) -> None:
    """Create a WAL-consistent snapshot using SQLite's online backup API."""
    src_conn = sqlite3.connect(str(src_path))
    dst_conn = sqlite3.connect(str(dst_path))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()


def build_gdrive_bundle(skip_frontend_build: bool = False) -> Path:
    fe_dir = ROOT_DIR / "frontend"
    fe_root_files = [p for p in fe_dir.iterdir() if p.is_file()] if fe_dir.exists() else []
    scan_paths = [
        ROOT_DIR / "canopy",
        ROOT_DIR / "scripts",
        ROOT_DIR / "tests",
        DOCS_DIR,
        ROOT_DIR / ".env.example",
        ROOT_DIR / "README.md",
        ROOT_DIR / "requirements.txt",
        ADAPTION_RECEIPTS_DIR,
        DATA_DIR / "manifests",
        DATA_DIR / "ghost_population",
        fe_dir / "src",
        *fe_root_files,
    ]
    leaks = check_no_leaked_secrets(scan_paths)
    if leaks:
        raise RuntimeError(f"Secret hygiene gate failed: {leaks}")

    ok_py, py_out = run_pytest_gate()
    if not ok_py:
        raise RuntimeError(f"Pytest gate failed:\n{py_out}")

    if not skip_frontend_build:
        ok_fe, fe_out = run_frontend_build_gate()
        if not ok_fe:
            raise RuntimeError(f"Frontend build gate failed:\n{fe_out}")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dist_root = ROOT_DIR / "dist"
    bundle_dir = dist_root / f"CANOPY_OS_OotyHacks2026_Mission02_{ts}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # 1. Docs & Reports
    shutil.copytree(DOCS_DIR, bundle_dir / "docs", dirs_exist_ok=True)
    if (ROOT_DIR / "README.md").exists():
        shutil.copy2(ROOT_DIR / "README.md", bundle_dir / "00_START_HERE_README.md")

    # 2. Receipts & Reports
    rep_dir = bundle_dir / "reports_and_receipts"
    rep_dir.mkdir(exist_ok=True)
    (rep_dir / "pytest_report.txt").write_text(py_out, encoding="utf-8")
    if ADAPTION_RECEIPTS_DIR.exists():
        shutil.copytree(ADAPTION_RECEIPTS_DIR, rep_dir / "adaption_receipts", dirs_exist_ok=True)

    # 3. Clean source code (without node_modules or .env*)
    src_dir = bundle_dir / "source_code"
    src_dir.mkdir(exist_ok=True)
    for sub in ("canopy", "scripts", "tests"):
        shutil.copytree(
            ROOT_DIR / sub,
            src_dir / sub,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            dirs_exist_ok=True,
        )
    fe_src = ROOT_DIR / "frontend"
    if fe_src.exists():
        shutil.copytree(
            fe_src,
            src_dir / "frontend",
            ignore=shutil.ignore_patterns("node_modules", ".vite", ".env*"),
            dirs_exist_ok=True,
        )
    for root_file in ("requirements.txt", ".env.example", ".gitignore", "README.md"):
        if (ROOT_DIR / root_file).exists():
            shutil.copy2(ROOT_DIR / root_file, src_dir / root_file)

    # 4. Sample Bundle (WAL-safe SQLite snapshot + fixtures + data artifacts)
    samp_dir = bundle_dir / "sample_bundle"
    samp_dir.mkdir(exist_ok=True)
    if DB_PATH.exists():
        _backup_sqlite(DB_PATH, samp_dir / "canopy_demo.db")
    for sub_name in ("stress_test", "ghost_population", "manifests"):
        src_sub = DATA_DIR / sub_name
        if src_sub.exists():
            shutil.copytree(src_sub, samp_dir / sub_name, dirs_exist_ok=True)
    adapted_parquet = DATA_DIR / "species_ecology_adapted.parquet"
    if adapted_parquet.exists():
        shutil.copy2(adapted_parquet, samp_dir / "species_ecology_adapted.parquet")
    models_manifest = MODELS_CACHE_DIR / "MANIFEST.json"
    if models_manifest.exists():
        shutil.copy2(models_manifest, samp_dir / "models_cache_MANIFEST.json")

    # 5. Manifest with SHA-256
    manifest: dict[str, Any] = {
        "generated_utc": ts,
        "pytest_summary": py_out.splitlines()[-1] if py_out else "passed",
        "files": {},
    }
    for f in sorted(bundle_dir.rglob("*")):
        if f.is_file():
            rel = f.relative_to(bundle_dir).as_posix()
            manifest["files"][rel] = {"bytes": f.stat().st_size, "sha256": _sha256(f)}
    (bundle_dir / "SUBMISSION_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    zip_path = dist_root / f"{bundle_dir.name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(bundle_dir.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(dist_root))

    print(f"[package_submission] Bundle created: {zip_path}")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & package CANOPY-OS for submission.")
    parser.add_argument("--skip-frontend-build", action="store_true")
    args = parser.parse_args()
    build_gdrive_bundle(skip_frontend_build=args.skip_frontend_build)


if __name__ == "__main__":
    main()

