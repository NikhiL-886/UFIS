"""Open-vocabulary Grounding DINO wrapper for text-to-box detection."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from .config import HF_CACHE_DIR, RuntimeConfig
from .prompt_parser import format_for_grounding


FrameInput = str | Path | Image.Image | np.ndarray


@dataclass
class GroundingResult:
    """Detected bounding boxes, confidence scores, and matched phrases."""

    boxes: np.ndarray  # (N, 4) float32 XYXY in pixel coordinates
    scores: list[float]
    phrases: list[str]


def _to_pil_rgb(frame: FrameInput) -> Image.Image:
    if isinstance(frame, (str, Path)):
        return Image.open(frame).convert("RGB")
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    if isinstance(frame, np.ndarray):
        arr = frame
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    raise TypeError(f"Unsupported frame input type: {type(frame)}")


def _align_phrase(raw_label: str, candidates: list[str]) -> str:
    lbl = raw_label.strip().lower().rstrip(".")
    if not lbl:
        return candidates[0] if candidates else ""
    for cand in candidates:
        if lbl == cand.lower():
            return cand
    for cand in candidates:
        c = cand.lower()
        if lbl in c or c in lbl:
            return cand
    return lbl


class GroundingDetector:
    """Cached Grounding DINO detector using Hugging Face transformers."""

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or RuntimeConfig.auto()
        self.model_id = self.config.grounding_dino_model_id
        self.device = self.config.device
        self._processor = None
        self._model = None
        self.load_time_s: float = 0.0

    def load(self) -> tuple[Any, Any]:
        """Load Grounding DINO processor and model once (cached under ./weights/hf_cache)."""
        if self._model is None or self._processor is None:
            t0 = time.perf_counter()
            HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            try:
                proc = AutoProcessor.from_pretrained(
                    self.model_id,
                    cache_dir=str(HF_CACHE_DIR),
                    local_files_only=True,
                )
                model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    self.model_id,
                    cache_dir=str(HF_CACHE_DIR),
                    local_files_only=True,
                )
            except Exception:
                proc = AutoProcessor.from_pretrained(
                    self.model_id,
                    cache_dir=str(HF_CACHE_DIR),
                )
                model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    self.model_id,
                    cache_dir=str(HF_CACHE_DIR),
                )
            model.eval()
            self._processor = proc
            self._model = model
            self.load_time_s = round(time.perf_counter() - t0, 3)

        self._model.to(self.device)
        return self._model, self._processor

    def offload_to_cpu(self) -> None:
        """Move model to CPU to free GPU VRAM during SAM 2 video propagation."""
        if self._model is not None and self.device == "cuda":
            self._model.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

    def detect(
        self,
        frame: FrameInput,
        phrases: list[str],
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
    ) -> GroundingResult:
        """Detect objects matching `phrases` in `frame` and return clipped XYXY boxes."""
        if not phrases:
            return GroundingResult(
                boxes=np.zeros((0, 4), dtype=np.float32),
                scores=[],
                phrases=[],
            )

        pil_img = _to_pil_rgb(frame)
        orig_w, orig_h = pil_img.size
        text_query = format_for_grounding(phrases)

        model, proc = self.load()
        inputs = proc(images=pil_img, text=text_query, return_tensors="pt")
        if inputs["input_ids"].shape[-1] > 256:
            raise ValueError(
                f"Prompt encodes to {inputs['input_ids'].shape[-1]} tokens, exceeding Grounding DINO's 256-token limit."
            )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        results = proc.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=float(box_threshold),
            text_threshold=float(text_threshold),
            target_sizes=[(orig_h, orig_w)],
        )[0]

        boxes_t = results["boxes"].detach().cpu().numpy()
        scores_t = results["scores"].detach().cpu().numpy().tolist()
        raw_labels = results.get("text_labels", results.get("labels", []))

        if len(boxes_t) == 0:
            return GroundingResult(
                boxes=np.zeros((0, 4), dtype=np.float32),
                scores=[],
                phrases=[],
            )

        boxes_arr = np.asarray(boxes_t, dtype=np.float32).reshape(-1, 4)
        boxes_arr[:, 0] = np.clip(boxes_arr[:, 0], 0.0, float(orig_w))
        boxes_arr[:, 1] = np.clip(boxes_arr[:, 1], 0.0, float(orig_h))
        boxes_arr[:, 2] = np.clip(boxes_arr[:, 2], 0.0, float(orig_w))
        boxes_arr[:, 3] = np.clip(boxes_arr[:, 3], 0.0, float(orig_h))

        valid_idx = [
            i
            for i, b in enumerate(boxes_arr)
            if (b[2] - b[0]) >= 2.0 and (b[3] - b[1]) >= 2.0
        ]
        if not valid_idx:
            return GroundingResult(
                boxes=np.zeros((0, 4), dtype=np.float32),
                scores=[],
                phrases=[],
            )

        boxes_arr = boxes_arr[valid_idx]
        scores_out = [round(float(scores_t[i]), 4) for i in valid_idx]
        phrases_out = [
            _align_phrase(str(raw_labels[i]) if i < len(raw_labels) else "", phrases)
            for i in valid_idx
        ]
        return GroundingResult(boxes=boxes_arr, scores=scores_out, phrases=phrases_out)


_DEFAULT_DETECTOR: GroundingDetector | None = None


def get_grounding_detector() -> GroundingDetector:
    """Return a shared singleton GroundingDetector instance."""
    global _DEFAULT_DETECTOR
    if _DEFAULT_DETECTOR is None:
        _DEFAULT_DETECTOR = GroundingDetector()
    return _DEFAULT_DETECTOR


def detect(
    frame: FrameInput,
    phrases: list[str],
    box_threshold: float = 0.35,
    text_threshold: float = 0.25,
) -> tuple[np.ndarray, list[float], list[str]]:
    """Convenience function returning `(boxes, scores, matched_phrases)`."""
    res = get_grounding_detector().detect(
        frame=frame,
        phrases=phrases,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
    )
    return res.boxes, res.scores, res.phrases
