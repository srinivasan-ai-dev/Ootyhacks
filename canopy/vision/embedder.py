"""CPU-optimized BioCLIP Vision & Tree-of-Life Taxonomic Anchor Embedder."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from canopy.config import MODELS_CACHE_DIR

NEG_ARTEFACT_PROMPTS = [
    "empty forest landscape with no animals or birds",
    "solid dense white fog wall with nothing visible",
    "blank dark pitch black camera trap frame",
    "unrecognizable motion blur streak with no animal",
]

BIODIVERSITY_PRESENCE_PROMPTS = [
    "a photo of a wild animal, mammal, bird, frog, or reptile",
    "Animalia Chordata wildlife in natural habitat",
]


class VisionEmbedder:
    """Thread-safe BioCLIP (imageomics/bioclip, ViT-B/16, 512-d) CPU embedder."""

    def __init__(self) -> None:
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._torch = None
        self._neg_text_vecs: np.ndarray | None = None
        self._bio_text_vecs: np.ndarray | None = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            import os
            from pathlib import Path

            # Force HF offline mode BEFORE importing open_clip/huggingface_hub when weights are cached
            hf_snap_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--imageomics--bioclip" / "snapshots"
            if hf_snap_root.exists() and any(hf_snap_root.iterdir()):
                os.environ["HF_HUB_OFFLINE"] = "1"

            import open_clip
            import torch

            torch.set_num_threads(4)
            self._torch = torch
            local_dir = MODELS_CACHE_DIR / "bioclip"
            model_id = "hf-hub:imageomics/bioclip"

            model, _, preprocess_val = open_clip.create_model_and_transforms(
                model_id,
                cache_dir=str(local_dir) if local_dir.exists() else None,
            )
            tokenizer = open_clip.get_tokenizer(model_id)
            model.to("cpu")
            model.eval()
            self._model = model
            self._preprocess = preprocess_val
            self._tokenizer = tokenizer

            self._neg_text_vecs = self.encode_texts(NEG_ARTEFACT_PROMPTS)
            self._bio_text_vecs = self.encode_texts(BIODIVERSITY_PRESENCE_PROMPTS)
        except Exception:
            self._model = None

    def is_ready(self) -> bool:
        self._ensure_loaded()
        return self._model is not None

    @staticmethod
    def _fallback_visual_embedding(img_rgb: np.ndarray) -> np.ndarray:
        """Deterministic 512-d RGB+gradient histogram descriptor when BioCLIP isn't loaded."""
        resized = cv2.resize(img_rgb, (64, 64), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
        h_hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [64], [0, 256]).flatten()
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)
        grid = cv2.resize(mag, (16, 20), interpolation=cv2.INTER_AREA).flatten()
        vec = np.concatenate([h_hist, v_hist, grid]).astype(np.float32)
        out = np.zeros(512, dtype=np.float32)
        n = min(512, vec.size)
        out[:n] = vec[:n]
        norm = float(np.linalg.norm(out))
        return out / norm if norm > 1e-12 else out

    def encode_image(self, img_rgb: np.ndarray) -> np.ndarray:
        """Encode an RGB uint8 image into L2-normalized float32 vector (512-d for BioCLIP)."""
        self._ensure_loaded()
        if self._model is None or self._preprocess is None or self._torch is None:
            return self._fallback_visual_embedding(img_rgb)

        pil = Image.fromarray(img_rgb)
        tensor = self._preprocess(pil).unsqueeze(0)
        with self._torch.no_grad():
            feat = self._model.encode_image(tensor).squeeze(0).cpu().numpy().astype(np.float32)
        norm = float(np.linalg.norm(feat))
        return (feat / norm).astype(np.float32) if norm > 1e-12 else feat

    def encode_texts(self, prompts: list[str]) -> np.ndarray:
        """Encode list of Tree-of-Life text prompts into [N, 512] L2-normalized float32 matrix."""
        self._ensure_loaded()
        if self._model is None or self._tokenizer is None or self._torch is None:
            # Deterministic hash projection fallback so unit tests run offline cleanly
            vecs = []
            for p in prompts:
                rng = np.random.default_rng(abs(hash(p)) % (2**32))
                v = rng.normal(size=512).astype(np.float32)
                v /= float(np.linalg.norm(v)) + 1e-12
                vecs.append(v)
            return np.stack(vecs, axis=0) if vecs else np.zeros((0, 512), dtype=np.float32)

        tokens = self._tokenizer(prompts)
        with self._torch.no_grad():
            feats = self._model.encode_text(tokens).cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
        return (feats / norms).astype(np.float32)

    def encode_roi_with_context(
        self,
        crop_rgb: np.ndarray,
        full_emb: np.ndarray | None,
        total_rois: int,
    ) -> np.ndarray:
        """Mothbot-style per-ROI embedding: independent when K>1, balanced context blend when K==1."""
        crop_emb = self.encode_image(crop_rgb)
        if full_emb is None or total_rois > 1:
            return crop_emb
        blended = 0.65 * crop_emb + 0.35 * full_emb
        norm = float(np.linalg.norm(blended))
        return (blended / norm).astype(np.float32) if norm > 1e-12 else crop_emb

    def neglabel_bio_vs_artefact(self, img_emb: np.ndarray) -> tuple[float, float]:
        """Compare cosine score against Animalia presence prompts vs NegLabel foliage/artefact prompts."""
        self._ensure_loaded()
        if self._neg_text_vecs is None or self._bio_text_vecs is None:
            return 0.5, 0.25
        bio_sim = float(np.max(self._bio_text_vecs @ img_emb))
        neg_sim = float(np.max(self._neg_text_vecs @ img_emb))
        return round(bio_sim, 4), round(neg_sim, 4)

    @staticmethod
    def tree_of_life_prompt(
        taxonomic_order: str = "",
        taxonomic_family: str = "",
        taxonomic_genus: str = "",
        scientific_name: str = "",
        common_name: str = "",
    ) -> str:
        """Format taxonomic lineage into BioCLIP's high-contrast TreeOfLife prompt."""
        if common_name and common_name.strip():
            return f"a photo of a {common_name.strip()}"
        parts = ["Animalia"]
        for rank in (taxonomic_order, taxonomic_family, taxonomic_genus, scientific_name):
            if rank and rank.strip():
                parts.append(rank.strip())
        return " ".join(parts)

    def encode_species_prototype(
        self,
        taxonomic_order: str = "",
        taxonomic_family: str = "",
        taxonomic_genus: str = "",
        scientific_name: str = "",
        common_name: str = "",
    ) -> np.ndarray:
        """Blend common-name visual prompt (0.65) with Tree-of-Life taxonomic prompt (0.35)."""
        tol_parts = [p.strip() for p in ("Animalia", taxonomic_order, taxonomic_family, scientific_name) if p and p.strip()]
        tol_prompt = " ".join(tol_parts)
        if common_name and common_name.strip():
            c_prompt = f"a photo of a {common_name.strip()}"
            vecs = self.encode_texts([c_prompt, tol_prompt])
            blend = 0.65 * vecs[0] + 0.35 * vecs[1]
            norm = float(np.linalg.norm(blend))
            return (blend / norm).astype(np.float32) if norm > 1e-12 else vecs[0]
        return self.encode_texts([tol_prompt])[0]


VISION_EMBEDDER = VisionEmbedder()

