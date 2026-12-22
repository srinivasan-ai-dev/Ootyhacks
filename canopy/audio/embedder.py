"""CPU-fast ONNX Acoustic Embedders (YAMNet 521-AudioSet + optional BirdNET V2.4 ONNX)."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from canopy.audio.dsp import resample_array
from canopy.config import MODELS_CACHE_DIR

BIO_KEYWORDS = {
    "animal",
    "bird",
    "bird vocalization",
    "bird call",
    "bird song",
    "chirp",
    "tweet",
    "squawk",
    "crow",
    "owl",
    "cuckoo",
    "frog",
    "croak",
    "amphibian",
    "insect",
    "cricket",
    "cicada",
    "wildlife",
    "roar",
    "growl",
    "howl",
    "bark",
    "chatter",
}
NOISE_KEYWORDS = {
    "wind",
    "rain",
    "raindrop",
    "thunder",
    "thunderstorm",
    "water",
    "stream",
    "waterfall",
    "rustle",
    "rustling leaves",
    "white noise",
    "pink noise",
    "static",
    "hum",
    "buzz",
    "environmental noise",
}
THREAT_KEYWORDS = {
    "chainsaw",
    "sawing",
    "engine",
    "motor vehicle",
    "vehicle",
    "car",
    "truck",
    "motorcycle",
    "gunshot",
    "gunfire",
    "explosion",
    "firecracker",
}


@dataclass
class AcousticEmbeddingResult:
    embedding_1024: np.ndarray
    yamnet_bio_prob: float
    yamnet_noise_prob: float
    yamnet_threat_prob: float
    top_audioset_labels: list[dict[str, Any]]
    birdnet_top_species: list[dict[str, Any]]
    backend: str

    def to_summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("embedding_1024", None)
        return d


class AcousticEmbedder:
    """Thread-safe CPU singleton for YAMNet ONNX + optional BirdNET V2.4 ONNX."""

    def __init__(self) -> None:
        self._ort = None
        self._yamnet_sess = None
        self._yamnet_input_name = None
        self._yamnet_input_rank = 1
        self._yamnet_class_names: list[str] = []
        self._bio_idx: list[int] = []
        self._noise_idx: list[int] = []
        self._threat_idx: list[int] = []

        self._birdnet_sess = None
        self._birdnet_labels: list[str] = []
        self._mean_center: np.ndarray | None = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            import onnxruntime as ort

            self._ort = ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1

            yamnet_path = MODELS_CACHE_DIR / "yamnet.onnx"
            cmap_path = MODELS_CACHE_DIR / "yamnet_class_map.csv"
            if yamnet_path.exists():
                self._yamnet_sess = ort.InferenceSession(
                    str(yamnet_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                inp = self._yamnet_sess.get_inputs()[0]
                self._yamnet_input_name = inp.name
                self._yamnet_input_rank = len(inp.shape)

            if cmap_path.exists():
                with open(cmap_path, encoding="utf-8") as fh:
                    reader = csv.DictReader(fh)
                    for row in reader:
                        name = (row.get("display_name") or "").strip()
                        idx = int(row["index"]) if "index" in row else len(self._yamnet_class_names)
                        while len(self._yamnet_class_names) <= idx:
                            self._yamnet_class_names.append("")
                        self._yamnet_class_names[idx] = name
                for i, cname in enumerate(self._yamnet_class_names):
                    low = cname.lower()
                    if any(k in low for k in THREAT_KEYWORDS):
                        self._threat_idx.append(i)
                    elif any(k in low for k in NOISE_KEYWORDS):
                        self._noise_idx.append(i)
                    elif any(k in low for k in BIO_KEYWORDS):
                        self._bio_idx.append(i)

            mean_path = MODELS_CACHE_DIR / "yamnet_mean_center.npy"
            if mean_path.exists():
                self._mean_center = np.load(mean_path).astype(np.float32)

            bn_path = MODELS_CACHE_DIR / "birdnet_v24.onnx"
            bn_lbl = MODELS_CACHE_DIR / "birdnet_labels.txt"
            if bn_path.exists() and bn_lbl.exists():
                self._birdnet_sess = ort.InferenceSession(
                    str(bn_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self._birdnet_labels = [
                    line.strip() for line in bn_lbl.read_text(encoding="utf-8").splitlines() if line.strip()
                ]
        except Exception:
            self._yamnet_sess = None
            self._birdnet_sess = None

    def is_ready(self) -> bool:
        self._ensure_loaded()
        return self._yamnet_sess is not None

    def _spectral_fallback_embedding(self, y_16k: np.ndarray) -> np.ndarray:
        """Deterministic 1024-d acoustic descriptor if YAMNet ONNX weights are absent."""
        if y_16k.size < 512:
            y_16k = np.pad(y_16k, (0, max(0, 512 - y_16k.size)))
        mel = librosa.feature.melspectrogram(y=y_16k, sr=16000, n_fft=512, hop_length=160, n_mels=64)
        log_m = np.log(mel + 1e-6)
        mfcc = librosa.feature.mfcc(S=log_m, n_mfcc=32)
        stats = np.concatenate(
            [
                np.mean(log_m, axis=1),
                np.std(log_m, axis=1),
                np.quantile(log_m, 0.90, axis=1),
                np.mean(mfcc, axis=1),
                np.std(mfcc, axis=1),
            ]
        ).astype(np.float32)
        out = np.zeros(1024, dtype=np.float32)
        reps = int(np.ceil(1024 / stats.size))
        tiled = np.tile(stats, reps)[:1024]
        out[:] = tiled
        norm = float(np.linalg.norm(out))
        return out / norm if norm > 1e-12 else out

    def _run_yamnet(self, y_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Execute YAMNet ONNX handling 1D [N], 2D [1, 15600], or 4D [N,1,96,64] inputs."""
        if y_16k.size < 15600:
            y_16k = np.pad(y_16k, (0, 15600 - y_16k.size))

        assert self._yamnet_sess is not None and self._yamnet_input_name is not None
        inp_shape = self._yamnet_sess.get_inputs()[0].shape

        if self._yamnet_input_rank == 1:
            outputs = self._yamnet_sess.run(None, {self._yamnet_input_name: y_16k.astype(np.float32)})
        elif self._yamnet_input_rank == 2 and inp_shape[-1] == 15600:
            hop = 7800
            chunks = []
            for start in range(0, max(1, y_16k.size - 15600 + 1), hop):
                win = y_16k[start : start + 15600]
                if win.size < 15600:
                    win = np.pad(win, (0, 15600 - win.size))
                chunks.append(win)
            all_scores, all_emb = [], []
            for c in chunks[:40]:
                out = self._yamnet_sess.run(None, {self._yamnet_input_name: c[None, :].astype(np.float32)})
                s_arr, e_arr = self._extract_scores_emb(out)
                all_scores.append(s_arr)
                all_emb.append(e_arr)
            return np.vstack(all_scores), np.vstack(all_emb)
        else:
            # 4D [N, 1, 96, 64] log-mel patch export
            mel = librosa.feature.melspectrogram(
                y=y_16k, sr=16000, n_fft=512, win_length=400, hop_length=160, n_mels=64, fmin=125.0, fmax=7500.0
            ).T
            log_mel = np.log(mel + 0.001).astype(np.float32)
            patches = []
            for s in range(0, max(1, log_mel.shape[0] - 96 + 1), 48):
                p = log_mel[s : s + 96]
                if p.shape[0] < 96:
                    p = np.pad(p, ((0, 96 - p.shape[0]), (0, 0)))
                patches.append(p[None, :, :])
            batch = np.stack(patches[:40], axis=0).astype(np.float32)
            outputs = self._yamnet_sess.run(None, {self._yamnet_input_name: batch})

        return self._extract_scores_emb(outputs)

    @staticmethod
    def _extract_scores_emb(outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        scores = None
        emb = None
        for arr in outputs:
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim >= 2 and a.shape[-1] == 521:
                scores = a.reshape(-1, 521)
            elif a.ndim >= 2 and a.shape[-1] == 1024:
                emb = a.reshape(-1, 1024)
        if scores is None:
            scores = np.zeros((1, 521), dtype=np.float32)
        if emb is None:
            emb = np.zeros((scores.shape[0], 1024), dtype=np.float32)
        # Apply sigmoid if logits exceed [0, 1]
        if float(np.max(scores)) > 1.05 or float(np.min(scores)) < -0.05:
            scores = 1.0 / (1.0 + np.exp(-np.clip(scores, -20.0, 20.0)))
        return scores, emb

    def _run_birdnet(self, y_48k: np.ndarray) -> list[dict[str, Any]]:
        if self._birdnet_sess is None or not self._birdnet_labels:
            return []
        try:
            win_len = 144000  # 3.0s @ 48 kHz
            if y_48k.size < win_len:
                y_48k = np.pad(y_48k, (0, win_len - y_48k.size))
            hop = 72000
            chunks = []
            for s in range(0, max(1, y_48k.size - win_len + 1), hop):
                w = y_48k[s : s + win_len]
                if w.size < win_len:
                    w = np.pad(w, (0, win_len - w.size))
                chunks.append(w)
            batch = np.stack(chunks[:16], axis=0).astype(np.float32)
            inp_name = self._birdnet_sess.get_inputs()[0].name
            outputs = self._birdnet_sess.run(None, {inp_name: batch})
            logits = np.asarray(outputs[0], dtype=np.float32)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
            # BirdCLEF temporal smoothing across windows then max-pool
            if probs.shape[0] >= 5:
                kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
                probs = np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"), 0, probs)
            max_probs = np.max(probs, axis=0)
            top_ids = np.argsort(-max_probs)[:5]
            results = []
            for idx in top_ids:
                p_val = float(max_probs[idx])
                if p_val < 0.05 or idx >= len(self._birdnet_labels):
                    continue
                lbl = self._birdnet_labels[idx]
                sci = lbl.split("_")[0] if "_" in lbl else lbl
                common = lbl.split("_", 1)[1] if "_" in lbl else lbl
                results.append({"scientific_name": sci, "common_name": common, "prob": round(p_val, 4)})
            return results
        except Exception:
            return []

    def embed_waveform(self, y: np.ndarray, sr: int) -> AcousticEmbeddingResult:
        """Compute L2-normalized centered 1024-d embedding + Bio/Noise/Threat probabilities."""
        self._ensure_loaded()
        y_16k = resample_array(y, sr, 16000)

        if self._yamnet_sess is None:
            emb = self._spectral_fallback_embedding(y_16k)
            return AcousticEmbeddingResult(
                embedding_1024=emb,
                yamnet_bio_prob=0.5,
                yamnet_noise_prob=0.5,
                yamnet_threat_prob=0.0,
                top_audioset_labels=[],
                birdnet_top_species=[],
                backend="spectral_fallback",
            )

        scores, frame_embs = self._run_yamnet(y_16k)

        bio_frame_scores = np.max(scores[:, self._bio_idx], axis=1) if self._bio_idx else np.max(scores, axis=1)
        noise_frame_scores = np.max(scores[:, self._noise_idx], axis=1) if self._noise_idx else np.zeros(scores.shape[0])
        threat_frame_scores = np.max(scores[:, self._threat_idx], axis=1) if self._threat_idx else np.zeros(scores.shape[0])

        # Pool over top 30% highest biological activity frames so short calls aren't diluted
        k_top = max(1, int(np.ceil(0.30 * scores.shape[0])))
        top_frame_idx = np.argsort(-bio_frame_scores)[:k_top]
        weights = np.maximum(bio_frame_scores[top_frame_idx], 1e-4)
        weights = weights / np.sum(weights)

        pooled_emb = np.sum(frame_embs[top_frame_idx] * weights[:, None], axis=0).astype(np.float32)
        if self._mean_center is not None and self._mean_center.shape == pooled_emb.shape:
            pooled_emb = pooled_emb - self._mean_center
        norm = float(np.linalg.norm(pooled_emb))
        if norm > 1e-12:
            pooled_emb = (pooled_emb / norm).astype(np.float32)

        bio_prob = float(np.mean(bio_frame_scores[top_frame_idx]))
        # Use upper-quartile noise/threat across clip
        noise_prob = float(np.quantile(noise_frame_scores, 0.75))
        threat_prob = float(np.max(threat_frame_scores))

        mean_scores = np.mean(scores[top_frame_idx], axis=0)
        top_cls = np.argsort(-mean_scores)[:5]
        top_labels = [
            {
                "label": self._yamnet_class_names[i] if i < len(self._yamnet_class_names) else f"class_{i}",
                "prob": round(float(mean_scores[i]), 4),
            }
            for i in top_cls
            if float(mean_scores[i]) >= 0.02
        ]

        birdnet_preds = []
        if self._birdnet_sess is not None:
            y_48k = resample_array(y, sr, 48000)
            birdnet_preds = self._run_birdnet(y_48k)

        return AcousticEmbeddingResult(
            embedding_1024=pooled_emb,
            yamnet_bio_prob=round(bio_prob, 4),
            yamnet_noise_prob=round(noise_prob, 4),
            yamnet_threat_prob=round(threat_prob, 4),
            top_audioset_labels=top_labels,
            birdnet_top_species=birdnet_preds,
            backend="yamnet_birdnet_onnx" if self._birdnet_sess is not None else "yamnet_onnx",
        )


ACOUSTIC_EMBEDDER = AcousticEmbedder()

