"""Tests for Section 4B Vision quality, Night-IR haze protection, LAB CLAHE & blank frames."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from canopy.audio.dsp import MediaDecodeError
from canopy.vision.detector import ROI_DETECTOR
from canopy.vision.quality import compute_visual_quality, load_image_rgb


def _make_animal_scene() -> np.ndarray:
    img = np.full((320, 420, 3), [35, 55, 38], dtype=np.uint8)
    cv2.ellipse(img, (210, 170), (75, 45), 0, 0, 360, (175, 110, 55), -1)
    cv2.circle(img, (280, 140), 25, (195, 130, 70), -1)
    cv2.line(img, (150, 160), (260, 180), (40, 20, 10), 4)
    return img


def test_sharpness_and_haze_degradation() -> None:
    sharp_img = _make_animal_scene()
    q_sharp, _ = compute_visual_quality(sharp_img, render_key=None)

    blurred = cv2.GaussianBlur(sharp_img, (21, 21), 6.0)
    q_blur, _ = compute_visual_quality(blurred, render_key=None)
    assert q_sharp.sharpness_score > q_blur.sharpness_score

    foggy = np.clip(sharp_img.astype(np.float32) * 0.30 + 255.0 * 0.88 * 0.70, 0, 255).astype(np.uint8)
    q_fog, dehazed = compute_visual_quality(foggy, render_key=None)
    assert q_fog.haze_fog_index > 0.55
    assert dehazed is not None and dehazed.shape == foggy.shape


def test_night_ir_not_misflagged_as_fog() -> None:
    # Dark nocturnal scene with bright focused animal subject
    dark_night = np.full((320, 420, 3), [6, 6, 8], dtype=np.uint8)
    cv2.ellipse(dark_night, (210, 170), (60, 40), 0, 0, 360, (210, 210, 210), -1)
    q_night, _ = compute_visual_quality(dark_night, render_key=None)
    assert q_night.haze_fog_index < 0.50
    assert q_night.sharpness_score > 0.30


def test_blank_foliage_rejection_and_corrupt_image(tmp_path: Path) -> None:
    blank = np.full((240, 320, 3), [40, 58, 38], dtype=np.uint8)
    rois, sal, _ = ROI_DETECTOR.detect(blank, render_key=None)
    assert len(rois) == 0 or sal < 0.25

    bad_jpg = tmp_path / "bad.jpg"
    bad_jpg.write_bytes(b"corrupt")
    with pytest.raises(MediaDecodeError):
        load_image_rgb(bad_jpg)

