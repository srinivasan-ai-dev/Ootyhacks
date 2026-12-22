"""Visual quality diagnostics (sharpness, Night-IR-safe haze/fog, exposure) + LAB CLAHE recovery."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from canopy.audio.dsp import MediaDecodeError
from canopy.config import CACHE_DIR, CONFIG


@dataclass
class VisionQualityReport:
    present: bool
    width_px: int
    height_px: int
    sharpness_score: float
    haze_fog_index: float
    exposure_score: float
    mean_luminance: float
    clahe_applied: bool
    dehazed_image_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_image_rgb(image_path: str | Path) -> np.ndarray:
    """Safely decode JPG/PNG/WEBP/grayscale/RGBA into HxWx3 uint8 RGB numpy array."""
    p = Path(image_path)
    if not p.exists() or p.stat().st_size == 0:
        raise MediaDecodeError(f"Image missing or empty: {p}")
    try:
        with Image.open(p) as img:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
                raise MediaDecodeError(f"Invalid decoded image shape for {p}")
            return arr
    except MediaDecodeError:
        raise
    except Exception as exc:
        raise MediaDecodeError(f"Corrupt or unreadable image {p}: {exc}") from exc


def resize_max_edge(img_rgb: np.ndarray, max_edge: int = 640) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    m = max(h, w)
    if m <= max_edge:
        return img_rgb
    scale = float(max_edge) / float(m)
    new_w, new_h = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    return cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def compute_visual_quality(
    img_rgb: np.ndarray,
    render_key: str | None = None,
) -> tuple[VisionQualityReport, np.ndarray | None]:
    """
    Compute resolution-normalized nocturnal-safe sharpness, Night-IR-safe haze/fog index,
    exposure score, and non-destructive LAB-space CLAHE/dehazed preview.
    """
    orig_h, orig_w = img_rgb.shape[:2]
    work = resize_max_edge(img_rgb, CONFIG.vision_work_max_edge)
    h, w = work.shape[:2]

    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    v_global = float(np.var(lap))

    # Nocturnal-safe top-25% block Laplacian variance over 8x8 grid
    grid_vars: list[float] = []
    bh = max(4, h // 8)
    bw = max(4, w // 8)
    for r in range(0, h, bh):
        for c in range(0, w, bw):
            patch_g = gray[r : r + bh, c : c + bw]
            patch_l = lap[r : r + bh, c : c + bw]
            if patch_g.size < 16:
                continue
            # Ignore saturated white flash blocks
            if float(np.mean(patch_g > 250)) > 0.70:
                continue
            grid_vars.append(float(np.var(patch_l)))
    if grid_vars:
        grid_vars.sort(reverse=True)
        k_top = max(1, int(np.ceil(0.25 * len(grid_vars))))
        v_top = float(np.mean(grid_vars[:k_top]))
    else:
        v_top = v_global
    sharpness_score = float(np.clip(1.0 - np.exp(-(0.70 * v_top + 0.30 * v_global) / 180.0), 0.0, 1.0))

    # Dark-channel haze/fog index with Night-IR atmospheric clamp A >= 0.50
    img_f = work.astype(np.float32) / 255.0
    min_ch = np.min(img_f, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark_ch = cv2.erode(min_ch, kernel)

    flat_dark = dark_ch.reshape(-1)
    top_k = max(1, int(np.ceil(0.001 * flat_dark.size)))
    bright_idx = np.argpartition(flat_dark, -top_k)[-top_k:]
    mean_lum_raw = float(np.mean(gray) / 255.0)
    a_est = float(np.mean(np.max(img_f.reshape(-1, 3)[bright_idx], axis=1)))
    a_clamped = max(0.50, a_est)

    t_bar = float(1.0 - 0.95 * np.mean(dark_ch / a_clamped))
    y_norm = gray.astype(np.float32) / 255.0
    rms_contrast = float(np.std(y_norm))
    contrast_penalty = (1.0 - min(1.0, rms_contrast / 0.22)) if mean_lum_raw > 0.25 else 0.0
    haze_fog_index = float(np.clip(0.60 * (1.0 - t_bar) + 0.40 * contrast_penalty, 0.0, 1.0))

    # Exposure diagnostics
    under_frac = float(np.mean(y_norm < 0.04))
    over_frac = float(np.mean(y_norm > 0.97))
    extreme_penalty = 0.50 if (mean_lum_raw < 0.06 or mean_lum_raw > 0.94) else 0.0
    exposure_score = float(np.clip(1.0 - max(under_frac, over_frac) - extreme_penalty, 0.0, 1.0))

    # Non-destructive LAB-space CLAHE + optional dark-channel dehazing preview
    dehazed_full = work.astype(np.float32) / 255.0
    if haze_fog_index > CONFIG.haze_trigger_threshold:
        t_map = np.clip(1.0 - 0.85 * (dark_ch / a_clamped), 0.20, 1.0)[:, :, None]
        dehazed_full = np.clip((dehazed_full - a_clamped) / t_map + a_clamped, 0.0, 1.0)
    dehazed_u8 = np.clip(dehazed_full * 255.0, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(dehazed_u8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe_clip = 2.0 if haze_fog_index > CONFIG.haze_trigger_threshold else CONFIG.clahe_clip_limit
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    preview_rgb = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
    # Match original aspect dimensions if requested by slider overlay
    if preview_rgb.shape[:2] != (orig_h, orig_w):
        preview_rgb = cv2.resize(preview_rgb, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)

    dehazed_url = None
    if render_key:
        out_dir = CACHE_DIR / "dehazed"
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_key = hashlib.md5(render_key.encode("utf-8")).hexdigest()[:12]
        out_path = out_dir / f"{safe_key}_dehazed.jpg"
        Image.fromarray(preview_rgb).save(out_path, format="JPEG", quality=90)
        dehazed_url = f"/media/cache/dehazed/{out_path.name}"

    report = VisionQualityReport(
        present=True,
        width_px=orig_w,
        height_px=orig_h,
        sharpness_score=round(sharpness_score, 4),
        haze_fog_index=round(haze_fog_index, 4),
        exposure_score=round(exposure_score, 4),
        mean_luminance=round(mean_lum_raw, 4),
        clahe_applied=True,
        dehazed_image_url=dehazed_url,
    )
    return report, preview_rgb

