"""Download & verify ONNX + BioCLIP foundation weights into models_cache/ for offline use."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import httpx

from canopy.config import MODELS_CACHE_DIR

ONNX_ARTIFACTS = [
    {
        "filename": "yamnet.onnx",
        "urls": [
            "https://huggingface.co/audiomagic/yamnet-onnx/resolve/main/yamnet.onnx",
            "https://huggingface.co/mydubber-org/yamnet-onnx/resolve/main/yamnet.onnx",
        ],
        "required": True,
    },
    {
        "filename": "yamnet_class_map.csv",
        "urls": [
            "https://huggingface.co/audiomagic/yamnet-onnx/resolve/main/yamnet_class_map.csv",
            "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv",
        ],
        "required": True,
    },
    {
        "filename": "yolov8n.onnx",
        "urls": [
            "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx",
            "https://huggingface.co/undeadrewrite/tessera-models/resolve/main/yolov8n.onnx",
        ],
        "required": False,
    },
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_mirrors(dest: Path, urls: list[str], timeout: float = 90.0) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    headers = {"User-Agent": "CANOPY-OS/1.0"}
    with httpx.Client(headers=headers, timeout=timeout, follow_redirects=True) as client:
        for url in urls:
            try:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    with open(tmp, "wb") as out:
                        for chunk in resp.iter_bytes(65536):
                            out.write(chunk)
                    tmp.replace(dest)
                return True
            except Exception as exc:
                print(f"[warn] Mirror failed for {dest.name} ({url}): {exc}")
    return False


def main(download_bioclip: bool = True, download_birdnet: bool = True) -> dict[str, Any]:
    MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"artifacts": {}}

    for item in ONNX_ARTIFACTS:
        dest = MODELS_CACHE_DIR / item["filename"]
        ok = download_with_mirrors(dest, item["urls"])
        manifest["artifacts"][item["filename"]] = {
            "present": ok,
            "size_bytes": dest.stat().st_size if dest.exists() else 0,
            "sha256": _sha256(dest) if dest.exists() else None,
        }
        print(f"[warm_models] {item['filename']}: present={ok}")

    # Optional BirdNET V2.4 ONNX from huggingface_hub if published under standard filenames
    if download_birdnet:
        bn_dest = MODELS_CACHE_DIR / "birdnet_v24.onnx"
        bn_lbl = MODELS_CACHE_DIR / "birdnet_labels.txt"
        try:
            from huggingface_hub import list_repo_files, hf_hub_download

            files = list_repo_files("justinchuby/BirdNET-onnx")
            onnx_file = next((f for f in files if f.endswith(".onnx")), None)
            lbl_file = next((f for f in files if "label" in f.lower() and f.endswith(".txt")), None)
            if onnx_file:
                dl_o = Path(hf_hub_download("justinchuby/BirdNET-onnx", onnx_file))
                bn_dest.write_bytes(dl_o.read_bytes())
            if lbl_file:
                dl_l = Path(hf_hub_download("justinchuby/BirdNET-onnx", lbl_file))
                bn_lbl.write_bytes(dl_l.read_bytes())
            manifest["artifacts"]["birdnet_v24.onnx"] = {"present": bn_dest.exists(), "repo": "justinchuby/BirdNET-onnx"}
            print(f"[warm_models] birdnet_v24.onnx: present={bn_dest.exists()}")
        except Exception as exc:
            print(f"[warn] BirdNET ONNX optional download skipped: {exc}")

    # Warm BioCLIP (imageomics/bioclip, 599 MB ViT-B/16) if torch + open_clip installed
    if download_bioclip:
        try:
            from canopy.vision.embedder import VISION_EMBEDDER

            ready = VISION_EMBEDDER.is_ready()
            manifest["artifacts"]["imageomics/bioclip"] = {"present": ready}
            print(f"[warm_models] imageomics/bioclip: ready={ready}")
        except Exception as exc:
            print(f"[warn] BioCLIP warm skipped: {exc}")

    manifest_path = MODELS_CACHE_DIR / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    main()

