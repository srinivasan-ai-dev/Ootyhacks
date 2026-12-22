# CANOPY-OS Demo Runbook & Pre-Submission Checklist

## 1. Local Startup (Works 100% Offline After Setup)
```powershell
.\.venv\Scripts\python.exe -m uvicorn canopy.api.main:app --host 127.0.0.1 --port 8000
# Opens integrated FastAPI + React UI directly at http://127.0.0.1:8000
```

## 2. Offline Failover Check
1. Toggle Wi-Fi off or set `CANOPY_OFFLINE_MODE=1`.
2. Verify `GET /api/health` returns `status: "OK"` with cached `BioCLIP`, `YAMNet ONNX`, and SQLite DB ready.
3. Verify `GET /api/observations/{id}/dossier` falls back cleanly to `OFFLINE_DETERMINISTIC`.

## 3. 3-Minute Live Judge Demo Script (16:9 Screen)
1. **View 1 — Live Triage (60s):**
   - Click **"Overlapping Frog + Bird Call"** -> show Log-Mel vs **PCEN Denoised** toggle and clickable `[t, f]` event boxes isolating both bands simultaneously.
   - Click **"Misty Camera + Crisp Call"** -> drag **CLAHE Dehazed Slider** and inspect **Evidence Tug-of-War** showing `alpha_v` downweighted while audio preserves accuracy.
   - Click **"Unknown Amphibian Backoff"** -> emphasize CANOPY-OS refuses to force a known label and climbs acoustic/Tree-of-Life anchors (`Anura Nocturnal Amphibian Guild`).
   - Click **"Wind & Rain Noise Decoy"** -> rejected cleanly as `NOISE_ARTEFACT`.
2. **View 2 — Uncharted Clusters (35s):**
   - Inspect Canvas UMAP scatter separating `BIOLOGICAL_CANDIDATE` (`U-01`) vs `ENV_ARTEFACT` (`A-01`) + cross-modal `±30 min` site links.
3. **View 3 & 4 — Ecological Trends & Priority Queue (35s):**
   - Adjust the **5 Interactive Priority Weight Sliders** live to show transparent scientific triage.
4. **View 5 & 12 AM Slot (50s):**
   - Open **Provenance & Eval** -> show Adaption `score_before -> score_after` receipts + non-leaky held-out benchmark.
   - Open **12 AM Mission Slot** -> submit a question or drop file showing `Frozen Eval Mode` checksum lock.

## 4. 12:00 AM Drop Command
```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_drop --source data/midnight_drop --name 12am_drop
```

## 5. Package for GitHub & Google Drive
```powershell
.\.venv\Scripts\python.exe -m scripts.package_submission
```

