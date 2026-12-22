"""Bioacoustic DSP: multi-format decode, SOS bandpass, PCEN, NDSI, ACI_norm, and spectrogram rendering."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import matplotlib
import numpy as np
import soundfile as sf
from scipy import signal

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from canopy.config import CACHE_DIR, CONFIG


class MediaDecodeError(RuntimeError):
    """Raised when an audio or image file cannot be decoded."""


@dataclass
class AudioDspFeatures:
    present: bool
    duration_s: float
    sr_dsp: int
    snr_active_db: float
    snr_global_db: float
    ndsi: float
    aci_norm: float
    spectral_entropy: float
    tonality: float
    crest_factor: float
    noise_floor_db: float
    nyquist_clamped: bool
    cicada_harmonic_ratio: float = 0.0
    spectrogram_url: str | None = None
    pcen_spectrogram_url: str | None = None
    spectrogram_meta: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_audio_safe(
    audio_path: str | Path,
    target_sr: int | None = None,
    max_duration_s: float = 60.0,
) -> tuple[np.ndarray, int]:
    """Decode audio via soundfile -> PyAV -> librosa fallback chain into mono float32."""
    p = Path(audio_path)
    if not p.exists() or p.stat().st_size == 0:
        raise MediaDecodeError(f"Audio file missing or empty: {p}")

    y: np.ndarray | None = None
    sr: int | None = None

    # 1. soundfile (fastest for WAV/FLAC/OGG)
    try:
        data, sr_sf = sf.read(str(p), dtype="float32", always_2d=True)
        max_samples = int(max_duration_s * sr_sf)
        if data.shape[0] > max_samples:
            data = data[:max_samples]
        y = np.mean(data, axis=1).astype(np.float32)
        sr = int(sr_sf)
    except Exception:
        y = None

    # 2. PyAV (bundled FFmpeg for MP3 / M4A / AAC)
    if y is None:
        try:
            import av

            chunks: list[np.ndarray] = []
            with av.open(str(p)) as container:
                audio_stream = next((s for s in container.streams if s.type == "audio"), None)
                if audio_stream is None:
                    raise MediaDecodeError(f"No audio stream found in {p}")
                sr = int(audio_stream.rate or 16000)
                total_samples = 0
                limit = int(max_duration_s * sr)
                resampler = None
                try:
                    from av.audio.resampler import AudioResampler

                    resampler = AudioResampler(format="flt", layout="mono", rate=sr)
                except Exception:
                    resampler = None

                def _append_frame(frm: Any) -> bool:
                    nonlocal total_samples
                    arr = frm.to_ndarray()
                    if arr.ndim == 2:
                        arr = np.mean(arr, axis=0)
                    arr = arr.astype(np.float32)
                    if arr.size == 0:
                        return False
                    if resampler is None and float(np.max(np.abs(arr))) > 2.0:
                        arr = arr / 32768.0
                    chunks.append(arr)
                    total_samples += arr.shape[0]
                    return total_samples >= limit

                done = False
                for frame in container.decode(audio_stream):
                    if resampler is not None:
                        for of in resampler.resample(frame):
                            if _append_frame(of):
                                done = True
                                break
                    else:
                        if _append_frame(frame):
                            done = True
                    if done:
                        break
                if resampler is not None and not done:
                    for of in resampler.resample(None):
                        if _append_frame(of):
                            break
            if chunks:
                y = np.concatenate(chunks)[:limit].astype(np.float32)
        except Exception:
            y = None

    # 3. librosa fallback
    if y is None:
        try:
            y_lib, sr_lib = librosa.load(str(p), sr=None, mono=True, duration=max_duration_s)
            y = np.asarray(y_lib, dtype=np.float32)
            sr = int(sr_lib)
        except Exception as exc:
            raise MediaDecodeError(f"Failed to decode audio {p}: {exc}") from exc

    if y is None or sr is None or y.size == 0:
        raise MediaDecodeError(f"Decoded empty waveform for {p}")

    # Clean non-finite samples and remove DC offset
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    y = (y - float(np.mean(y))).astype(np.float32)

    if target_sr is not None and target_sr != sr:
        g = int(np.gcd(sr, target_sr))
        up, down = target_sr // g, sr // g
        y = signal.resample_poly(y, up, down).astype(np.float32)
        sr = target_sr

    peak = float(np.max(np.abs(y)))
    if peak > 1.0:
        y = (y / peak).astype(np.float32)
    return y, sr


def bandpass_condition(y: np.ndarray, sr: int, low_hz: float = 80.0, high_hz: float = 16000.0) -> tuple[np.ndarray, bool]:
    """Apply numerically stable 4th-order Butterworth SOS bandpass."""
    if y.size < 32 or float(np.max(np.abs(y))) < 1e-9:
        return y.copy(), False
    nyq_safe = 0.45 * float(sr)
    clamped = high_hz > nyq_safe
    hi = min(high_hz, nyq_safe)
    lo = min(low_hz, hi * 0.5)
    if hi <= lo + 10.0:
        return y.copy(), clamped
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=float(sr), output="sos")
    padlen = min(3 * (2 * len(sos) + 1), y.size - 1)
    y_filt = signal.sosfiltfilt(sos, y, padlen=padlen).astype(np.float32)
    return y_filt, clamped


def compute_audio_dsp(
    y: np.ndarray,
    sr: int,
    render_key: str | None = None,
    events: list[dict[str, Any]] | None = None,
) -> tuple[AudioDspFeatures, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute noise-subtracted STFT, SNR_active, NDSI, duration-normalized ACI_norm,
    spectral entropy, tonality, crest factor, and optionally render Log-Mel + PCEN PNGs.
    Returns (features, P_clean, freqs, times).
    """
    duration_s = float(y.size) / float(max(sr, 1))
    if y.size < 128 or float(np.max(np.abs(y))) < 1e-8 or duration_s < 0.05:
        empty_feats = AudioDspFeatures(
            present=True,
            duration_s=duration_s,
            sr_dsp=sr,
            snr_active_db=-40.0,
            snr_global_db=-40.0,
            ndsi=0.0,
            aci_norm=0.0,
            spectral_entropy=1.0,
            tonality=0.0,
            crest_factor=1.0,
            noise_floor_db=-80.0,
            nyquist_clamped=False,
        )
        return empty_feats, np.zeros((1, 1), dtype=np.float32), np.array([0.0]), np.array([0.0])

    y_bp, nyq_clamped = bandpass_condition(y, sr, low_hz=80.0, high_hz=16000.0)
    n_fft = 2048 if sr >= 32000 else 1024
    hop_length = max(128, n_fft // 4)
    if y_bp.size < n_fft:
        y_bp = np.pad(y_bp, (0, n_fft - y_bp.size))

    stft = librosa.stft(y_bp, n_fft=n_fft, hop_length=hop_length, window="hann")
    mag = np.abs(stft).astype(np.float32)
    power = (mag**2).astype(np.float32)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(mag.shape[1]), sr=sr, hop_length=hop_length)

    # Zero-pad safe noise floor estimation from lowest 15% active non-zero frames
    frame_energy = power.sum(axis=0)
    non_pad = frame_energy > 1e-12
    if int(np.sum(non_pad)) < 3:
        non_pad = np.ones_like(frame_energy, dtype=bool)
    p_valid = power[:, non_pad]
    k_low = max(1, int(np.ceil(0.15 * p_valid.shape[1])))
    sorted_bins = np.sort(p_valid, axis=1)
    noise_floor = np.mean(sorted_bins[:, :k_low], axis=1, keepdims=True)
    noise_floor = np.maximum(noise_floor, 1e-12)

    p_clean = np.maximum(power - 1.2 * noise_floor, 0.05 * power)

    # Bio-band mask [200..11000 Hz] clamped safely below Nyquist
    f_hi_bio = min(11000.0, 0.45 * float(sr))
    bio_mask = (freqs >= 200.0) & (freqs <= f_hi_bio)
    if not np.any(bio_mask):
        bio_mask = np.ones_like(freqs, dtype=bool)

    bio_frame_p = power[bio_mask, :].sum(axis=0)
    bio_noise_scalar = float(noise_floor[bio_mask, 0].sum())
    active_frames = bio_frame_p > (2.0 * bio_noise_scalar)
    if not np.any(active_frames):
        thresh = np.quantile(bio_frame_p, 0.80)
        active_frames = bio_frame_p >= thresh

    act_sig = float(p_clean[bio_mask][:, active_frames].sum())
    act_noise = float(noise_floor[bio_mask, 0].sum()) * max(1, int(np.sum(active_frames)))
    snr_active_db = float(np.clip(10.0 * np.log10((act_sig + 1e-12) / (act_noise + 1e-12)), -40.0, 60.0))

    glob_sig = float(p_clean[bio_mask][:, non_pad].sum())
    glob_noise = float(noise_floor[bio_mask, 0].sum()) * max(1, int(np.sum(non_pad)))
    snr_global_db = float(np.clip(10.0 * np.log10((glob_sig + 1e-12) / (glob_noise + 1e-12)), -40.0, 60.0))
    noise_floor_db = float(np.clip(10.0 * np.log10(float(np.mean(noise_floor[bio_mask])) + 1e-12), -90.0, 0.0))

    # Welch PSD for NDSI
    nperseg = min(y_bp.size, n_fft)
    f_w, p_w = signal.welch(y_bp, fs=float(sr), nperseg=nperseg)
    e_bio = float(np.sum(p_w[(f_w >= 2000.0) & (f_w <= min(11000.0, 0.45 * float(sr)))]))
    e_anth = float(np.sum(p_w[(f_w >= 200.0) & (f_w <= 1500.0)]))
    ndsi = float((e_bio - e_anth) / (e_bio + e_anth + 1e-12))

    # Duration-normalized ACI_norm over 1.0s clumped sub-windows
    mag_bio = mag[bio_mask, :]
    frames_per_sec = max(4, int(round(sr / hop_length)))
    n_clumps = max(1, mag_bio.shape[1] // frames_per_sec)
    aci_clumps: list[float] = []
    for c_idx in range(n_clumps):
        start_f = c_idx * frames_per_sec
        end_f = mag_bio.shape[1] if c_idx == n_clumps - 1 else (c_idx + 1) * frames_per_sec
        sub = mag_bio[:, start_f:end_f]
        if sub.shape[1] < 2:
            continue
        diff_sum = np.sum(np.abs(np.diff(sub, axis=1)), axis=1)
        denom = np.sum(sub, axis=1) + 1e-9
        aci_clumps.append(float(np.mean(diff_sum / denom)))
    aci_norm = float(np.clip(np.mean(aci_clumps) if aci_clumps else 0.0, 0.0, 2.0))

    # Spectral Entropy & Tonality
    psd_bio = p_w[(f_w >= 200.0) & (f_w <= f_hi_bio)]
    if psd_bio.size > 1 and float(np.sum(psd_bio)) > 1e-12:
        p_dist = psd_bio / float(np.sum(psd_bio))
        spectral_entropy = float(-np.sum(p_dist * np.log(p_dist + 1e-12)) / np.log(psd_bio.size))
    else:
        spectral_entropy = 1.0
    flatness = librosa.feature.spectral_flatness(S=mag_bio + 1e-9)[0]
    tonality = float(np.clip(1.0 - float(np.median(flatness)), 0.0, 1.0))

    # Temporal crest factor + HPSS insect/cicada chorus ratio (separates flat drone vs modulated calls)
    rms_env = np.sqrt(np.mean(y_bp**2)) + 1e-9
    crest_factor = float(np.clip(float(np.max(np.abs(y_bp))) / rms_env, 1.0, 30.0))
    try:
        h_mag, p_mag = librosa.decompose.hpss(mag_bio, margin=1.5)
        h_sum = float(np.sum(h_mag))
        p_sum = float(np.sum(p_mag))
        cicada_harmonic_ratio = round(h_sum / max(h_sum + p_sum, 1e-9), 4)
    except Exception:
        cicada_harmonic_ratio = 0.5

    spec_url = None
    pcen_url = None
    spec_meta = None
    if render_key:
        spec_url, pcen_url, spec_meta = render_spectrograms(
            y_bp=y_bp,
            sr=sr,
            render_key=render_key,
            events=events or [],
        )

    feats = AudioDspFeatures(
        present=True,
        duration_s=duration_s,
        sr_dsp=sr,
        snr_active_db=round(snr_active_db, 2),
        snr_global_db=round(snr_global_db, 2),
        ndsi=round(ndsi, 4),
        aci_norm=round(aci_norm, 4),
        spectral_entropy=round(spectral_entropy, 4),
        tonality=round(tonality, 4),
        crest_factor=round(crest_factor, 2),
        noise_floor_db=round(noise_floor_db, 2),
        nyquist_clamped=nyq_clamped,
        cicada_harmonic_ratio=cicada_harmonic_ratio,
        spectrogram_url=spec_url,
        pcen_spectrogram_url=pcen_url,
        spectrogram_meta=spec_meta,
    )
    return feats, p_clean, freqs, times


def render_spectrograms(
    y_bp: np.ndarray,
    sr: int,
    render_key: str,
    events: list[dict[str, Any]] | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Render both Log-Mel and PCEN spectrograms + exact plot-box metadata for UI SVG sync."""
    out_dir = CACHE_DIR / "spectrograms"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_key = hashlib.md5(render_key.encode("utf-8")).hexdigest()[:12]

    fmax = min(12000.0, 0.45 * float(sr))
    fmin = 80.0
    n_fft = 2048 if sr >= 32000 else 1024
    hop_length = max(128, n_fft // 4)
    duration_s = max(0.1, float(y_bp.size) / float(max(sr, 1)))

    mel = librosa.feature.melspectrogram(
        y=y_bp,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=128,
        fmin=fmin,
        fmax=fmax,
    )
    log_mel = librosa.power_to_db(mel + 1e-10, ref=np.max)
    # PCEN expects scaled amplitude/power envelope
    pcen_spec = librosa.pcen(mel * (2.0**31), sr=sr, hop_length=hop_length)

    width_px, height_px, dpi = 960, 360, 100
    spec_path = out_dir / f"{safe_key}_logmel.png"
    pcen_path = out_dir / f"{safe_key}_pcen.png"

    plot_meta: dict[str, Any] = {}
    for target_path, matrix, cmap, title in (
        (spec_path, log_mel, "magma", "Log-Mel Spectrogram"),
        (pcen_path, pcen_spec, "viridis", "PCEN Noise-Suppressed Spectrogram"),
    ):
        fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#0b1215")
        ax = fig.add_axes([0.08, 0.14, 0.89, 0.76], facecolor="#0b1215")
        ax.imshow(
            matrix,
            origin="lower",
            aspect="auto",
            extent=[0.0, duration_s, fmin, fmax],
            cmap=cmap,
        )
        ax.set_ylabel("Hz", color="#94a3b8", fontsize=9)
        ax.set_xlabel("Time (s)", color="#94a3b8", fontsize=9)
        ax.set_title(title, color="#e2e8f0", fontsize=10, loc="left", pad=6)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e293b")
        fig.savefig(target_path, dpi=dpi, facecolor=fig.get_facecolor())
        if not plot_meta:
            pos = ax.get_position()
            plot_meta = {
                "width_px": width_px,
                "height_px": height_px,
                "plot_left_px": int(round(pos.x0 * width_px)),
                "plot_right_px": int(round(pos.x1 * width_px)),
                "plot_top_px": int(round((1.0 - pos.y1) * height_px)),
                "plot_bottom_px": int(round((1.0 - pos.y0) * height_px)),
                "duration_s": round(duration_s, 3),
                "f_min_hz": round(fmin, 1),
                "f_max_hz": round(fmax, 1),
            }
        plt.close(fig)

    return (
        f"/media/cache/spectrograms/{spec_path.name}",
        f"/media/cache/spectrograms/{pcen_path.name}",
        plot_meta,
    )


def resample_array(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Fast polyphase resampling between DSP stream and ONNX stream sample rates."""
    if orig_sr == target_sr or y.size == 0:
        return y.astype(np.float32, copy=False)
    g = int(np.gcd(orig_sr, target_sr))
    return signal.resample_poly(y, target_sr // g, orig_sr // g).astype(np.float32)

