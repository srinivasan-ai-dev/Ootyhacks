"""Multi-animal ROI detector (YOLOv8n / MegaDetector ONNX + OpenCV saliency fallback)."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from canopy.config import CACHE_DIR, CONFIG, MODELS_CACHE_DIR

# COCO animal & threat class mapping for YOLOv8n fallback
COCO_ANIMAL_IDS = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
COCO_THREAT_IDS = {0, 2, 3, 5, 7}  # person, car, motorcycle, bus, truck


@dataclass
class DetectedROI:
    roi_index: int
    bbox_norm: tuple[float, float, float, float]  # (x1, y1, x2, y2) in [0..1]
    confidence: float
    category: str  # ANIMAL | THREAT_HUMAN
    source_detector: str
    crop_rgb: np.ndarray | None = None

    def to_meta(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("crop_rgb", None)
        return d


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-9
        inds = np.where((inter / union) <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class AnimalROIDetector:
    """Thread-safe multi-animal detector supporting MegaDetector/YOLOv8n ONNX + OpenCV saliency."""

    def __init__(self) -> None:
        self._sess = None
        self._mode = "saliency_fallback"
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1

            md_path = MODELS_CACHE_DIR / "megadetector.onnx"
            yolo_path = MODELS_CACHE_DIR / "yolov8n.onnx"

            if md_path.exists():
                self._sess = ort.InferenceSession(str(md_path), sess_options=opts, providers=["CPUExecutionProvider"])
                self._mode = "megadetector_onnx"
            elif yolo_path.exists():
                self._sess = ort.InferenceSession(str(yolo_path), sess_options=opts, providers=["CPUExecutionProvider"])
                self._mode = "yolov8n_onnx"
        except Exception:
            self._sess = None
            self._mode = "saliency_fallback"

    def is_ready(self) -> bool:
        self._ensure_loaded()
        return self._sess is not None

    def _run_onnx(self, img_rgb: np.ndarray) -> tuple[list[DetectedROI], float]:
        assert self._sess is not None
        inp = self._sess.get_inputs()[0]
        inp_shape = inp.shape
        h, w = img_rgb.shape[:2]

        # Handle YOLOv8n NCHW [1, 3, 640, 640] float32 or MegaDetector NHWC [1, 320, 320, 3]
        if len(inp_shape) == 4 and inp_shape[1] == 3:
            target_size = int(inp_shape[2]) if isinstance(inp_shape[2], int) else 640
            resized = cv2.resize(img_rgb, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
            tensor = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        else:
            target_size = int(inp_shape[1]) if isinstance(inp_shape[1], int) else 320
            resized = cv2.resize(img_rgb, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
            tensor = resized[None, ...].astype(np.uint8 if "uint8" in inp.type else np.float32)
            if tensor.dtype == np.float32:
                tensor = tensor / 255.0

        raw = np.asarray(self._sess.run(None, {inp.name: tensor})[0], dtype=np.float32)
        if raw.ndim == 3 and raw.shape[0] == 1:
            raw = raw[0]

        boxes: list[list[float]] = []
        scores: list[float] = []
        cats: list[str] = []

        if self._mode == "yolov8n_onnx" and raw.shape[0] == 84:
            preds = raw.T  # [8400, 84]
            cls_scores = preds[:, 4:]
            best_cls = np.argmax(cls_scores, axis=1)
            best_conf = cls_scores[np.arange(preds.shape[0]), best_cls]
            mask = best_conf >= CONFIG.roi_conf_threshold
            for row, c_id, conf in zip(preds[mask], best_cls[mask], best_conf[mask]):
                c_int = int(c_id)
                if c_int in COCO_ANIMAL_IDS:
                    cat = "ANIMAL"
                elif c_int in COCO_THREAT_IDS:
                    cat = "THREAT_HUMAN"
                else:
                    continue
                cx, cy, bw, bh = row[:4] / float(target_size)
                boxes.append([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0])
                scores.append(float(conf))
                cats.append(cat)
        elif raw.shape[0] in (7, 8) or raw.shape[-1] in (7, 8):
            preds = raw.T if raw.shape[0] in (7, 8) and raw.shape[1] > 10 else raw
            for row in preds:
                if row.shape[0] < 7:
                    continue
                cx, cy, bw, bh = row[:4]
                if max(cx, cy, bw, bh) > 1.5:
                    cx, cy, bw, bh = cx / target_size, cy / target_size, bw / target_size, bh / target_size
                a_sc, p_sc, v_sc = float(row[4]), float(row[5]), float(row[6])
                best = max(a_sc, p_sc, v_sc)
                if best < CONFIG.roi_conf_threshold:
                    continue
                cat = "ANIMAL" if a_sc >= max(p_sc, v_sc) else "THREAT_HUMAN"
                boxes.append([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0])
                scores.append(best)
                cats.append(cat)

        if not boxes:
            return [], 0.0

        box_arr = np.clip(np.asarray(boxes, dtype=np.float32), 0.0, 1.0)
        score_arr = np.asarray(scores, dtype=np.float32)
        keep = _nms(box_arr, score_arr, iou_thresh=0.45)

        rois: list[DetectedROI] = []
        for idx in keep:
            x1, y1, x2, y2 = [float(v) for v in box_arr[idx]]
            if (x2 - x1) < 0.03 or (y2 - y1) < 0.03:
                continue
            rois.append(
                DetectedROI(
                    roi_index=len(rois),
                    bbox_norm=(round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)),
                    confidence=round(float(score_arr[idx]), 4),
                    category=cats[idx],
                    source_detector=self._mode,
                )
            )
        return rois, float(np.max(score_arr)) if rois else 0.0

    def _saliency_fallback(self, img_rgb: np.ndarray) -> tuple[list[DetectedROI], float]:
        """Lightweight foreground saliency & contour ROI proposer for small/obscured fauna."""
        h, w = img_rgb.shape[:2]
        small = cv2.resize(img_rgb, (256, 256), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        # Spectral residual approximation via FFT log-amplitude minus local average
        fft = np.fft.fft2(gray)
        log_amp = np.log(np.abs(fft) + 1e-6)
        phase = np.angle(fft)
        avg_log = cv2.blur(log_amp, (3, 3))
        residual = np.exp(log_amp - avg_log)
        sal = np.abs(np.fft.ifft2(residual * np.exp(1j * phase))) ** 2
        sal = cv2.GaussianBlur(sal, (9, 9), 2.5)
        sal_norm = (sal - float(sal.min())) / (float(sal.max() - sal.min()) + 1e-9)

        # Measure peak concentration vs flat foliage
        sal_energy = float(np.mean(sal_norm > 0.55) * float(np.std(sal_norm)))
        fg_score = float(np.clip(sal_energy * 8.0, 0.0, 1.0))
        if fg_score < 0.22:
            return [], fg_score

        thresh = (sal_norm > 0.55).astype(np.uint8) * 255
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rois: list[DetectedROI] = []
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[: CONFIG.roi_max_count]:
            area = cv2.contourArea(cnt)
            if area < (0.015 * 256 * 256) or area > (0.90 * 256 * 256):
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            x1, y1, x2, y2 = bx / 256.0, by / 256.0, (bx + bw) / 256.0, (by + bh) / 256.0
            rois.append(
                DetectedROI(
                    roi_index=len(rois),
                    bbox_norm=(round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)),
                    confidence=round(min(0.68, max(0.30, fg_score)), 4),
                    category="ANIMAL",
                    source_detector="saliency_fallback",
                )
            )
        return rois, fg_score

    def detect(
        self,
        img_rgb: np.ndarray,
        render_key: str | None = None,
    ) -> tuple[list[DetectedROI], float, str | None]:
        """Detect up to K wildlife/threat ROIs, extract padded RGB crops, and render bbox preview."""
        self._ensure_loaded()
        h, w = img_rgb.shape[:2]

        rois: list[DetectedROI] = []
        fg_saliency = 0.0
        if self._sess is not None:
            rois, fg_saliency = self._run_onnx(img_rgb)

        if not rois:
            sal_rois, sal_score = self._saliency_fallback(img_rgb)
            rois = sal_rois
            fg_saliency = max(fg_saliency, sal_score)

        # If neither ONNX nor saliency boxed an animal, check full-frame texture/contrast;
        # BioCLIP NegLabel in pipeline.py will decide wildlife vs blank foliage.
        if not rois and fg_saliency >= 0.18:
            rois = [
                DetectedROI(
                    roi_index=0,
                    bbox_norm=(0.05, 0.05, 0.95, 0.95),
                    confidence=round(max(0.45, fg_saliency), 4),
                    category="ANIMAL",
                    source_detector="full_frame_fallback",
                )
            ]

        # Rank by conf * sqrt(area) and cap at K=6
        def _roi_rank(r: DetectedROI) -> float:
            x1, y1, x2, y2 = r.bbox_norm
            return r.confidence * float(np.sqrt(max(1e-4, (x2 - x1) * (y2 - y1))))

        rois.sort(key=_roi_rank, reverse=True)
        rois = rois[: CONFIG.roi_max_count]

        for idx, r in enumerate(rois):
            r.roi_index = idx
            x1, y1, x2, y2 = r.bbox_norm
            pad_x = 0.12 * (x2 - x1)
            pad_y = 0.12 * (y2 - y1)
            px1 = max(0, int(round((x1 - pad_x) * w)))
            py1 = max(0, int(round((y1 - pad_y) * h)))
            px2 = min(w, int(round((x2 + pad_x) * w)))
            py2 = min(h, int(round((y2 + pad_y) * h)))
            if (px2 - px1) >= 16 and (py2 - py1) >= 16:
                r.crop_rgb = img_rgb[py1:py2, px1:px2].copy()
            else:
                r.crop_rgb = img_rgb.copy()

        annotated_url = None
        if render_key:
            out_dir = CACHE_DIR / "annotated"
            out_dir.mkdir(parents=True, exist_ok=True)
            safe_key = hashlib.md5(render_key.encode("utf-8")).hexdigest()[:12]
            out_path = out_dir / f"{safe_key}_annotated.jpg"
            pil_img = Image.fromarray(img_rgb.copy())
            draw = ImageDraw.Draw(pil_img)
            for r in rois:
                x1, y1, x2, y2 = r.bbox_norm
                color = "#ef4444" if r.category == "THREAT_HUMAN" else "#10b981"
                draw.rectangle([x1 * w, y1 * h, x2 * w, y2 * h], outline=color, width=3)
            pil_img.save(out_path, format="JPEG", quality=90)
            annotated_url = f"/media/cache/annotated/{out_path.name}"

        return rois, round(fg_saliency, 4), annotated_url


ROI_DETECTOR = AnimalROIDetector()

