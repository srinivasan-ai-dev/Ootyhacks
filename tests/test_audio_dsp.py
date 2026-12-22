"""Tests for Section 4B Audio DSP: bandpass, NDSI, ACI_norm, overlapping bands & edge cases."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from canopy.audio.dsp import MediaDecodeError, bandpass_condition, compute_audio_dsp, load_audio_safe
from canopy.audio.event_segmenter import segment_overlapping_events


def test_bandpass_and_nyquist_clamp() -> None:
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    y = 0.8 * np.sin(2 * np.pi * 25.0 * t) + 0.5 * np.sin(2 * np.pi * 1200.0 * t)
    y_filt, clamped = bandpass_condition(y, sr, low_hz=80.0, high_hz=16000.0)
    assert clamped is False
    # 25 Hz rumble strongly attenuated while 1200 Hz signal remains
    fft = np.abs(np.fft.rfft(y_filt))
    freqs = np.fft.rfftfreq(y_filt.size, 1.0 / sr)
    p_low = float(fft[np.argmin(np.abs(freqs - 25.0))])
    p_mid = float(fft[np.argmin(np.abs(freqs - 1200.0))])
    assert p_mid > 5.0 * p_low


def test_ndsi_aci_bio_vs_wind_rain_and_overlapping_bands() -> None:
    sr = 44100
    dur = 3.5
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(7)

    # Bio clip: modulated 3.5 kHz bird + 600 Hz frog call overlapping in time
    frog = ((np.sin(2 * np.pi * 5.0 * t) > 0.1).astype(np.float32)) * 0.45 * np.sin(2 * np.pi * 600.0 * t)
    bird = ((t > 0.5) & (t < 3.0)).astype(np.float32) * 0.5 * np.sin(
        2 * np.pi * (3800.0 * t + 300.0 * np.sin(2 * np.pi * 5.0 * t) / (2 * np.pi * 5.0))
    )
    y_bio = (frog + bird + 0.01 * rng.normal(size=t.size)).astype(np.float32)
    feats_bio, p_clean, freqs, times = compute_audio_dsp(y_bio, sr, render_key=None)
    assert feats_bio.ndsi > 0.15
    assert feats_bio.snr_active_db > 8.0
    assert feats_bio.aci_norm > 0.10

    events, overlap = segment_overlapping_events(y_bio, sr, p_clean, freqs, times)
    assert len(events) >= 2
    bands = {e.band_label for e in events}
    assert "LOW" in bands and "MID" in bands
    assert overlap is True

    # Low-frequency wind clip (<1.2 kHz) + broadband rain test
    from canopy.audio.dsp import bandpass_condition as _bp

    wind_raw = rng.normal(scale=0.5, size=t.size).astype(np.float32)
    wind_low, _ = _bp(wind_raw, sr, low_hz=90.0, high_hz=900.0)
    feats_wind, _, _, _ = compute_audio_dsp(wind_low, sr, render_key=None)
    assert feats_wind.ndsi < 0.0

    rain = rng.normal(scale=0.06, size=t.size).astype(np.float32)
    feats_noise, _, _, _ = compute_audio_dsp(rain, sr, render_key=None)
    assert feats_noise.spectral_entropy > 0.90


def test_audio_edge_cases_silent_and_corrupt(tmp_path: Path) -> None:
    sr = 16000
    silent = np.zeros(sr, dtype=np.float32)
    feats, _, _, _ = compute_audio_dsp(silent, sr)
    assert feats.snr_active_db == -40.0
    assert np.isfinite(feats.ndsi)

    bad_wav = tmp_path / "bad.wav"
    bad_wav.write_bytes(b"not a wav file")
    with pytest.raises(MediaDecodeError):
        load_audio_safe(bad_wav)

