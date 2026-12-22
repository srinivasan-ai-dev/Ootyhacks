"""Multi-band overlapping biological signal detector + bandpass sub-event isolator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import ndimage, signal

from canopy.audio.dsp import bandpass_condition


@dataclass
class AcousticSubEvent:
    event_index: int
    t_start_s: float
    t_end_s: float
    f_min_hz: float
    f_max_hz: float
    band_label: str  # LOW | MID | HIGH
    band_snr_db: float
    waveform_slice: np.ndarray

    def to_meta(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("waveform_slice", None)
        return d


def _temporal_smooth(arr: np.ndarray) -> np.ndarray:
    """BirdCLEF-inspired symmetric 5-tap temporal smoothing kernel."""
    if arr.size < 5:
        return arr
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
    return np.convolve(arr, kernel, mode="same")


def segment_overlapping_events(
    y_dsp: np.ndarray,
    sr_dsp: int,
    p_clean: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    max_events: int = 8,
) -> tuple[list[AcousticSubEvent], bool]:
    """
    Detect distinct time-frequency events across LOW / MID / HIGH biological frequency bands.
    Returns (sub_events, overlap_detected).
    """
    if y_dsp.size < 256 or p_clean.size <= 1 or times.size < 3:
        return [], False

    nyq_safe = 0.45 * float(sr_dsp)
    bands = [
        ("LOW", 150.0, min(1500.0, nyq_safe)),
        ("MID", 1500.0, min(5500.0, nyq_safe)),
        ("HIGH", 5500.0, min(12000.0, nyq_safe)),
    ]

    dt = float(times[1] - times[0]) if times.size > 1 else 0.02
    smooth_frames = max(3, int(round(0.06 / max(dt, 1e-4))))
    min_dur_s = 0.08
    merge_gap_s = 0.12

    detected: list[AcousticSubEvent] = []

    for band_label, b_lo, b_hi in bands:
        if b_hi <= b_lo + 40.0:
            continue
        f_mask = (freqs >= b_lo) & (freqs <= b_hi)
        if not np.any(f_mask):
            continue

        band_spec = p_clean[f_mask, :]
        band_freqs = freqs[f_mask]
        raw_env = np.sum(band_spec, axis=0)
        if raw_env.size == 0 or float(np.max(raw_env)) < 1e-12:
            continue

        env = ndimage.uniform_filter1d(_temporal_smooth(raw_env), size=smooth_frames)
        # Estimate noise floor from lower 20% non-zero frames in this band
        nz = env[env > 1e-12]
        if nz.size < 3:
            continue
        n_floor = float(np.quantile(nz, 0.20))
        theta_on = max(4.0 * n_floor, 1e-10)
        theta_off = max(2.0 * n_floor, 5e-11)

        # Hysteresis segmentation
        spans: list[tuple[int, int]] = []
        in_ev = False
        start_idx = 0
        for idx, val in enumerate(env):
            if not in_ev and val >= theta_on:
                in_ev = True
                start_idx = idx
            elif in_ev and val < theta_off:
                in_ev = False
                spans.append((start_idx, idx))
        if in_ev:
            spans.append((start_idx, len(env) - 1))

        # Merge close gaps
        merged: list[tuple[int, int]] = []
        for s_i, e_i in spans:
            t_s = float(times[s_i])
            if merged and (t_s - float(times[merged[-1][1]])) < merge_gap_s:
                merged[-1] = (merged[-1][0], e_i)
            else:
                merged.append((s_i, e_i))

        for s_i, e_i in merged:
            t_s = float(times[s_i])
            t_e = float(times[min(e_i, len(times) - 1)])
            if (t_e - t_s) < min_dur_s:
                continue

            sub_spec = band_spec[:, s_i : e_i + 1]
            freq_profile = np.sum(sub_spec, axis=1)
            total_p = float(np.sum(freq_profile))
            if total_p <= 1e-12:
                continue

            # Tight 90%-energy frequency interval around peak
            peak_idx = int(np.argmax(freq_profile))
            cum = np.cumsum(freq_profile) / total_p
            low_idx = int(np.searchsorted(cum, 0.05))
            high_idx = int(np.searchsorted(cum, 0.95))
            f_ev_lo = float(band_freqs[max(0, min(low_idx, peak_idx))])
            f_ev_hi = float(band_freqs[min(len(band_freqs) - 1, max(high_idx, peak_idx))])
            if f_ev_hi - f_ev_lo < 80.0:
                f_ev_lo = max(b_lo, float(band_freqs[peak_idx]) - 150.0)
                f_ev_hi = min(b_hi, float(band_freqs[peak_idx]) + 150.0)

            ev_mean_p = float(np.mean(env[s_i : e_i + 1]))
            band_snr = float(np.clip(10.0 * np.log10((ev_mean_p + 1e-12) / (n_floor + 1e-12)), -10.0, 50.0))

            # Bandpass isolate waveform slice for independent embedding
            i0 = max(0, int(round(t_s * sr_dsp)))
            i1 = min(y_dsp.size, int(round(t_e * sr_dsp)))
            y_slice = y_dsp[i0:i1]
            y_iso, _ = bandpass_condition(
                y_slice,
                sr_dsp,
                low_hz=max(80.0, 0.8 * f_ev_lo),
                high_hz=min(nyq_safe, 1.2 * f_ev_hi),
            )

            detected.append(
                AcousticSubEvent(
                    event_index=len(detected),
                    t_start_s=round(t_s, 3),
                    t_end_s=round(t_e, 3),
                    f_min_hz=round(f_ev_lo, 1),
                    f_max_hz=round(f_ev_hi, 1),
                    band_label=band_label,
                    band_snr_db=round(band_snr, 2),
                    waveform_slice=y_iso,
                )
            )

    # Sort by energy/SNR and cap max_events
    detected.sort(key=lambda e: e.band_snr_db, reverse=True)
    detected = detected[:max_events]
    detected.sort(key=lambda e: (e.t_start_s, e.f_min_hz))
    for i, ev in enumerate(detected):
        ev.event_index = i

    # Detect time-overlapping distinct bands (overlap > 0.10s)
    overlap_detected = False
    for i in range(len(detected)):
        for j in range(i + 1, len(detected)):
            if detected[i].band_label == detected[j].band_label:
                continue
            ov = min(detected[i].t_end_s, detected[j].t_end_s) - max(detected[i].t_start_s, detected[j].t_start_s)
            if ov > 0.10:
                overlap_detected = True
                break
        if overlap_detected:
            break

    return detected, overlap_detected

