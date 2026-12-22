# CANOPY-OS Demo Runbook & Pre-Submission Checklist

## 1. Local Startup (100% Offline After Setup)
```powershell
.\.venv\Scripts\python.exe -m uvicorn canopy.api.main:app --host 127.0.0.1 --port 8000
# Opens integrated FastAPI + React UI directly at http://127.0.0.1:8000
```

## 2. Offline Failover Check
1. Toggle Wi-Fi off or set `CANOPY_OFFLINE_MODE=1`.
2. Verify `GET /api/health` returns `status: "OK"` with cached `BioCLIP`, `YAMNet ONNX`, and SQLite DB ready.
3. Verify `GET /api/observations/{id}/dossier` falls back cleanly to `OFFLINE_DETERMINISTIC`.
4. Verify zero external CDN/font requests fail in browser DevTools Network tab.

## 3. 3-Minute Live Judge Demo Script (16:9 Screen — Exact Keyboard Shortcuts)
1. **`1` Live Triage (60s):**
   - Click **"Overlapping Frog + Bird Call"** -> toggle Log-Mel vs **PCEN Denoised** and click `[t, f]` event boxes isolating distinct frequency bands.
   - Click **"Misty Camera + Crisp Call"** -> drag **CLAHE Dehazed Slider** directly across the photo and inspect **Evidence Tug-of-War** showing `alpha_v ≈ 0.10` downweighted while audio preserves accuracy (`alpha_a = 1.00`).
   - Click **"Unknown Amphibian Backoff"** -> emphasize CANOPY-OS refuses to force a known label and backs off cleanly to `Anura Nocturnal Amphibian Guild`.
   - Click **"Wind & Rain Noise Decoy"** -> rejected cleanly as `NOISE_ARTEFACT` (muted slate OOD bar).
2. **`2` Ghost Population — 12th-Hour Bonus (60s):**
   - Show the **Firmware F2 false-positive surge (`2.28x` FPR)** on `CAL` and the **5-fold CV ablation** (`Dynamic Royle-Link HMM` vs `Naive Ever-Detected`).
   - Highlight the **`SOUTH` regional mirage** (`naive +11.5 pp` vs true HMM decline) and species-level ghost declines (`SP01`, `SP03`, `SP07`, `SP05`).
   - Adjust the **MILP verification budget / weights** and click **Solve MILP** to watch exact `0-1 ILP` site allocation update live (`BLIND_ONLY`, `>=2` sites per region).
3. **`3` Clusters (25s):**
   - Inspect the **Dual-Manifold Audio/Vision Canvas** (4 `BIOLOGICAL_CANDIDATE` clusters: `U-01..U-04`), scroll to zoom, drag to pan, and click a dot to inspect in Live Triage.
4. **`4` Trends & `5` Priority (20s):**
   - Show site telemetry + diel heatmap (`4` Trends), then adjust the **interactive priority weight sliders** live (`5` Priority).
5. **`6` Eval & AI + `M` 12 AM Slot (25s):**
   - Open **Eval & AI** -> show Adaption AI receipts (`8.0 -> 8.7`, `69.7%` win rate), honest transparency disclosures, and live leakage audit status.
   - Press **`M`** to open **12 AM Slot** -> submit a question or upload a drop file to display structured Q&A/gate results without modifying frozen weights.

## 4. 12:00 AM Drop Command
```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_drop --source data/midnight_drop --name 12am_drop
```

## 5. Package for GitHub & Google Drive
```powershell
.\.venv\Scripts\python.exe -m scripts.package_submission
```
