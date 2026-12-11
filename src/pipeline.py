"""Unified segmentation pipeline integrating BiRefNet, HQ-SAM, and plain SAM."""

from __future__ import annotations

import gc
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision import transforms

from .config import BIREFNET_DIR, HF_CACHE_DIR, RuntimeConfig, SAM_HQ_DIR, WEIGHTS_DIR

# Ensure third_party repositories are importable without modifying them.
for _tp_dir in (str(BIREFNET_DIR), str(SAM_HQ_DIR)):
    if _tp_dir not in sys.path:
        sys.path.insert(0, _tp_dir)

from image_proc import refine_foreground  # noqa: E402
from segment_anything import (  # noqa: E402
    SamPredictor,
    sam_model_registry,
    sam_model_registry_baseline,
)
from transformers import AutoModelForImageSegmentation  # noqa: E402


ImageInput = str | Path | Image.Image | np.ndarray


def load_rgb_image(image_input: ImageInput) -> Image.Image:
    """Load an image from disk, PIL Image, or numpy array as RGB PIL Image."""
    if isinstance(image_input, (str, Path)):
        return Image.open(image_input).convert("RGB")
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    if isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    raise TypeError(f"Unsupported image input type: {type(image_input)}")


def render_overlay(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    box: list[float] | np.ndarray | None = None,
    points: list[list[float]] | np.ndarray | None = None,
    point_labels: list[int] | np.ndarray | None = None,
    color: tuple[int, int, int] = (30, 180, 220),
    alpha: float = 0.5,
) -> np.ndarray:
    """Render semi-transparent mask overlay plus optional box/point prompts."""
    overlay = image_rgb.astype(np.float32).copy()
    mask_3 = np.clip(mask, 0.0, 1.0)[:, :, None]
    tint = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    # Darken background slightly and tint foreground for clear visual separation.
    overlay = overlay * (1.0 - alpha * mask_3) + tint * (alpha * mask_3)
    out = np.clip(overlay, 0, 255).astype(np.uint8)

    if box is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 100), thickness=max(2, min(out.shape[:2]) // 200))

    if points is not None:
        pts = np.asarray(points)
        labels = np.ones(len(pts), dtype=int) if point_labels is None else np.asarray(point_labels)
        radius = max(4, min(out.shape[:2]) // 100)
        for (px, py), lbl in zip(pts, labels):
            pt_color = (0, 255, 0) if int(lbl) == 1 else (255, 50, 50)
            cv2.circle(out, (int(round(px)), int(round(py))), radius, pt_color, -1)
            cv2.circle(out, (int(round(px)), int(round(py))), radius, (255, 255, 255), 1)
    return out


def make_cutout_rgba(
    image_pil: Image.Image,
    mask: np.ndarray,
    use_refine_fg: bool = True,
    device: str = "cpu",
) -> np.ndarray:
    """Create HxWx4 uint8 RGBA cutout with alpha equal to uint8-quantized mask."""
    alpha_u8 = np.round(np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
    if use_refine_fg:
        mask_pil = Image.fromarray(alpha_u8, mode="L")
        try:
            fg_pil = refine_foreground(image_pil, mask_pil, device=device)
            fg_rgb = np.array(fg_pil.convert("RGB"), dtype=np.uint8)
        except Exception:
            fg_rgb = np.array(image_pil, dtype=np.uint8)
    else:
        fg_rgb = np.array(image_pil, dtype=np.uint8)

    rgba = np.dstack([fg_rgb, alpha_u8])
    return rgba


class SegmentationPipeline:
    """Lazy-loading, VRAM-conscious wrapper around BiRefNet, HQ-SAM, and plain SAM."""

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or RuntimeConfig.auto()
        self._birefnet = None
        self._birefnet_id_loaded: str | None = None
        self._hq_sam = None
        self._hq_predictor: SamPredictor | None = None
        self._sam = None
        self._sam_predictor: SamPredictor | None = None
        self._yoloe = None
        self._yoloe_classes: tuple[str, ...] | None = None
        self._florence_model = None
        self._florence_processor = None
        self._active_on_gpu: str | None = None
        self.load_times: dict[str, float] = {}

    def _offload_others(self, keep: str) -> None:
        """Keep at most one model on GPU at a time when VRAM is < 8 GB."""
        if self.config.device != "cuda":
            return
        if self._active_on_gpu == keep:
            return
        for name, model in (
            ("birefnet", self._birefnet),
            ("hq_sam", self._hq_sam),
            ("sam", self._sam),
            ("yoloe", self._yoloe),
            ("florence", self._florence_model),
        ):
            if name != keep and model is not None:
                model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

    def load_birefnet(self, model_id: str | None = None) -> Any:
        """Load BiRefNet from Hugging Face (cached under ./weights/hf_cache)."""
        target_id = model_id or self.config.birefnet_model_id
        if self._birefnet is None or self._birefnet_id_loaded != target_id:
            t0 = time.perf_counter()
            self._offload_others("birefnet")
            HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            try:
                model = AutoModelForImageSegmentation.from_pretrained(
                    target_id,
                    trust_remote_code=True,
                    cache_dir=str(HF_CACHE_DIR),
                    local_files_only=True,
                )
            except Exception:
                model = AutoModelForImageSegmentation.from_pretrained(
                    target_id,
                    trust_remote_code=True,
                    cache_dir=str(HF_CACHE_DIR),
                )
            model.eval()
            self._birefnet = model
            self._birefnet_id_loaded = target_id
            self.load_times["birefnet"] = round(time.perf_counter() - t0, 3)

        self._offload_others("birefnet")
        self._birefnet.to(self.config.device)
        self._active_on_gpu = "birefnet" if self.config.device == "cuda" else None
        return self._birefnet

    def load_hq_sam(self) -> SamPredictor:
        """Load HQ-SAM predictor from local checkpoint."""
        if self._hq_sam is None:
            ckpt = self.config.hq_sam_checkpoint
            if not ckpt.exists():
                raise FileNotFoundError(
                    f"HQ-SAM checkpoint missing at {ckpt}. Run `make setup` first."
                )
            t0 = time.perf_counter()
            self._offload_others("hq_sam")
            model = sam_model_registry[self.config.hq_sam_model_type](checkpoint=str(ckpt))
            model.eval()
            self._hq_sam = model
            self._hq_predictor = SamPredictor(model)
            self.load_times["hq_sam"] = round(time.perf_counter() - t0, 3)

        self._offload_others("hq_sam")
        self._hq_sam.to(self.config.device)
        self._active_on_gpu = "hq_sam" if self.config.device == "cuda" else None
        assert self._hq_predictor is not None
        return self._hq_predictor

    def load_sam(self) -> SamPredictor:
        """Load plain SAM baseline predictor from local checkpoint."""
        if self._sam is None:
            ckpt = self.config.sam_checkpoint
            if not ckpt.exists():
                raise FileNotFoundError(
                    f"Plain SAM checkpoint missing at {ckpt}. Run `make setup` first."
                )
            t0 = time.perf_counter()
            self._offload_others("sam")
            model = sam_model_registry_baseline[self.config.sam_model_type](checkpoint=str(ckpt))
            model.eval()
            self._sam = model
            self._sam_predictor = SamPredictor(model)
            self.load_times["sam"] = round(time.perf_counter() - t0, 3)

        self._offload_others("sam")
        self._sam.to(self.config.device)
        self._active_on_gpu = "sam" if self.config.device == "cuda" else None
        assert self._sam_predictor is not None
        return self._sam_predictor

    def load_yoloe(self) -> Any:
        """Load open-vocabulary YOLOE detector for text-prompted box proposals."""
        if self._yoloe is None:
            from ultralytics import YOLOE, settings

            t0 = time.perf_counter()
            self._offload_others("yoloe")
            WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            settings.update({"weights_dir": str(WEIGHTS_DIR)})
            ckpt = self.config.yoloe_checkpoint
            model = YOLOE(str(ckpt))
            self._yoloe = model
            self._yoloe_classes = None
            self.load_times["yoloe"] = round(time.perf_counter() - t0, 3)

        self._offload_others("yoloe")
        self._yoloe.to(self.config.device)
        self._active_on_gpu = "yoloe" if self.config.device == "cuda" else None
        return self._yoloe

    def load_florence2(self) -> tuple[Any, Any]:
        """Load Florence-2 Vision-Language Model for referring-expression & OVD grounding."""
        if self._florence_model is None or self._florence_processor is None:
            from transformers import AutoProcessor, Florence2ForConditionalGeneration

            t0 = time.perf_counter()
            self._offload_others("florence")
            HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            dtype = torch.float16 if (self.config.device == "cuda" and self.config.use_fp16) else torch.float32
            model_id = self.config.florence_model_id
            try:
                proc = AutoProcessor.from_pretrained(model_id, cache_dir=str(HF_CACHE_DIR), local_files_only=True)
                model = Florence2ForConditionalGeneration.from_pretrained(
                    model_id, torch_dtype=dtype, cache_dir=str(HF_CACHE_DIR), local_files_only=True
                )
            except Exception:
                proc = AutoProcessor.from_pretrained(model_id, cache_dir=str(HF_CACHE_DIR))
                model = Florence2ForConditionalGeneration.from_pretrained(
                    model_id, torch_dtype=dtype, cache_dir=str(HF_CACHE_DIR)
                )
            model.eval()
            self._florence_processor = proc
            self._florence_model = model
            self.load_times["florence"] = round(time.perf_counter() - t0, 3)

        self._offload_others("florence")
        self._florence_model.to(self.config.device)
        self._active_on_gpu = "florence" if self.config.device == "cuda" else None
        return self._florence_model, self._florence_processor

    def _dedupe_boxes(
        self,
        dets: list[tuple[list[float], str, float]],
        iou_thresh: float = 0.75,
    ) -> list[tuple[list[float], str, float]]:
        kept: list[tuple[list[float], str, float]] = []
        for box, lbl, sc in dets:
            if not any(self._box_iou(box, kb) >= iou_thresh for kb, _, _ in kept):
                kept.append((box, lbl, sc))
        return kept

    @staticmethod
    def _is_fullframe_box(box: list[float], width: int, height: int, max_ratio: float = 0.88) -> bool:
        frame_area = float(max(1, width * height))
        box_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
        return (box_area / frame_area) >= max_ratio

    def _run_florence_phrase(
        self,
        image_pil: Image.Image,
        phrase: str,
        num_beams: int = 3,
    ) -> list[tuple[list[float], str, float]]:
        model, proc = self.load_florence2()
        dtype = torch.float16 if (self.config.device == "cuda" and self.config.use_fp16) else torch.float32
        w, h = image_pil.size

        def _infer(task: str) -> list[tuple[list[float], str, float]]:
            inputs = proc(text=task + phrase, images=image_pil, return_tensors="pt")
            inputs = {
                k: (v.to(self.config.device, dtype=dtype) if v.is_floating_point() else v.to(self.config.device))
                for k, v in inputs.items()
            }
            with torch.no_grad():
                ids = model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=128,
                    num_beams=num_beams,
                )
            txt = proc.batch_decode(ids, skip_special_tokens=False)[0]
            parsed = proc.post_process_generation(txt, task=task, image_size=(w, h))[task]
            boxes = parsed.get("bboxes", [])
            labels = parsed.get("bboxes_labels", parsed.get("labels", []))
            out: list[tuple[list[float], str, float]] = []
            for idx, b in enumerate(boxes):
                box_f = [float(v) for v in b]
                if self._is_fullframe_box(box_f, w, h):
                    continue
                lbl = labels[idx] if idx < len(labels) else phrase
                out.append((box_f, str(lbl), 1.0))
            return self._dedupe_boxes(out, iou_thresh=0.75)

        dets = _infer("<OPEN_VOCABULARY_DETECTION>")
        if not dets:
            dets = _infer("<CAPTION_TO_PHRASE_GROUNDING>")
        return dets

    def describe_image(self, image_path: ImageInput) -> str:
        """Generate a detailed natural-language caption of the image using Florence-2 VLM."""
        image_pil = load_rgb_image(image_path)
        model, proc = self.load_florence2()
        dtype = torch.float16 if (self.config.device == "cuda" and self.config.use_fp16) else torch.float32
        inputs = proc(text="<DETAILED_CAPTION>", images=image_pil, return_tensors="pt")
        inputs = {
            k: (v.to(self.config.device, dtype=dtype) if v.is_floating_point() else v.to(self.config.device))
            for k, v in inputs.items()
        }
        with torch.no_grad():
            ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=128,
                num_beams=3,
            )
        txt = proc.batch_decode(ids, skip_special_tokens=False)[0]
        return str(proc.post_process_generation(txt, task="<DETAILED_CAPTION>", image_size=image_pil.size)["<DETAILED_CAPTION>"])

    def detect_vlm_boxes(
        self,
        image_rgb: np.ndarray,
        text_prompt: str,
        exclude_prompt: str | None = None,
        num_beams: int = 3,
    ) -> list[tuple[list[float], str, float]]:
        """Detect bounding boxes for natural-language prompts via Florence-2 VLM."""
        targets = [self._clean_nl_prompt(t) for t in self._parse_prompt_classes(text_prompt)]
        targets = [t for t in targets if t]
        if not targets:
            raise ValueError("Provide a non-empty text prompt (e.g., 'the gold chain on the left').")
        image_pil = Image.fromarray(image_rgb)
        detections: list[tuple[list[float], str, float]] = []
        for phrase in targets:
            detections.extend(self._run_florence_phrase(image_pil, phrase, num_beams=num_beams))
        detections = self._dedupe_boxes(detections, iou_thresh=0.75)

        excludes = [self._clean_nl_prompt(t) for t in self._parse_prompt_classes(exclude_prompt)]
        excludes = [t for t in excludes if t]
        if excludes and detections:
            excl_boxes: list[list[float]] = []
            for ex in excludes:
                excl_boxes.extend(b for b, _, _ in self._run_florence_phrase(image_pil, ex, num_beams=num_beams))
            detections = [
                (box, lbl, sc)
                for box, lbl, sc in detections
                if not any(self._box_iou(box, eb) >= 0.50 for eb in excl_boxes)
            ]
        return detections

    @staticmethod
    def _clean_nl_prompt(phrase: str) -> str:
        """Strip conversational command wrappers (e.g. 'segment the ...') cleanly."""
        s = phrase.strip().strip(".?!")
        patterns = (
            r"^(?:please\s+|can you\s+|could you\s+|would you\s+)+",
            r"^(?:segment|find|detect|locate|highlight|extract|cut out|show me|mask|isolate)\s+",
        )
        changed = True
        while changed:
            changed = False
            for pat in patterns:
                new_s = re.sub(pat, "", s, flags=re.IGNORECASE).strip()
                if new_s and new_s != s:
                    s = new_s
                    changed = True
        return s

    @staticmethod
    def _parse_prompt_classes(prompt: str | None) -> list[str]:
        if not prompt:
            return []
        return [part.strip() for part in prompt.split(",") if part.strip()]

    @staticmethod
    def _box_iou(a: list[float], b: list[float]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0.0 else 0.0

    def _run_yoloe_classes(
        self,
        image_rgb: np.ndarray,
        classes: list[str],
        conf: float = 0.20,
    ) -> list[tuple[list[float], str, float]]:
        if not classes:
            return []
        model = self.load_yoloe()
        cls_key = tuple(classes)
        if self._yoloe_classes != cls_key:
            model.set_classes(classes)
            self._yoloe_classes = cls_key

        res = model.predict(image_rgb, conf=conf, verbose=False)[0]
        out: list[tuple[list[float], str, float]] = []
        if res.boxes is None:
            return out
        for box in res.boxes:
            cls_idx = int(box.cls[0])
            label = classes[cls_idx] if 0 <= cls_idx < len(classes) else str(cls_idx)
            score = float(box.conf[0])
            xyxy = [float(v) for v in box.xyxy[0].tolist()]
            out.append((xyxy, label, score))
        return out

    def detect_text_boxes(
        self,
        image_rgb: np.ndarray,
        text_prompt: str,
        exclude_prompt: str | None = None,
        conf: float = 0.20,
        exclude_iou: float = 0.55,
    ) -> list[tuple[list[float], str, float]]:
        """Detect bounding boxes matching `text_prompt`, filtering out `exclude_prompt` overlaps."""
        targets = self._parse_prompt_classes(text_prompt)
        if not targets:
            raise ValueError("Provide a non-empty text prompt (e.g., 'police' or 'person').")
        detections = self._run_yoloe_classes(image_rgb, targets, conf=conf)
        excludes = self._parse_prompt_classes(exclude_prompt)
        if excludes and detections:
            excl_dets = self._run_yoloe_classes(image_rgb, excludes, conf=max(0.12, conf * 0.75))
            excl_boxes = [b for b, _, _ in excl_dets]
            detections = [
                (box, lbl, sc)
                for box, lbl, sc in detections
                if not any(self._box_iou(box, eb) >= exclude_iou for eb in excl_boxes)
            ]
        return detections

    def segment_from_boxes(
        self,
        image_rgb: np.ndarray,
        boxes: list[list[float]],
        backend: str = "hq_sam",
        hq_token_only: bool = True,
    ) -> np.ndarray:
        """Segment all bounding boxes on `image_rgb` with a single image embedding and union masks."""
        h, w = image_rgb.shape[:2]
        if not boxes:
            return np.zeros((h, w), dtype=np.float32)

        predictor = self.load_hq_sam() if backend == "hq_sam" else self.load_sam()
        predictor.set_image(image_rgb)
        union_mask = np.zeros((h, w), dtype=np.float32)

        for box in boxes:
            kwargs: dict[str, Any] = {
                "point_coords": None,
                "point_labels": None,
                "box": np.asarray(box, dtype=np.float32),
                "multimask_output": False,
                "return_logits": True,
            }
            if backend == "hq_sam":
                kwargs["hq_token_only"] = hq_token_only
            with torch.no_grad():
                logits, _, _ = predictor.predict(**kwargs)
            prob = 1.0 / (1.0 + np.exp(-np.clip(logits[0].astype(np.float32), -40.0, 40.0)))
            union_mask = np.maximum(union_mask, prob)
        return np.clip(union_mask, 0.0, 1.0).astype(np.float32)

    def segment_text(
        self,
        image_path: ImageInput,
        text_prompt: str,
        exclude_prompt: str | None = None,
        conf: float = 0.20,
        detector: str = "florence2",
        hq_token_only: bool = True,
        refine_fg: bool = False,
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Run open-vocabulary text-to-box detection (Florence-2 VLM or YOLOE) + HQ-SAM segmentation."""
        image_pil = load_rgb_image(image_path)
        image_rgb = np.array(image_pil, dtype=np.uint8)
        t0 = time.perf_counter()

        if detector == "florence2":
            detections = self.detect_vlm_boxes(
                image_rgb,
                text_prompt=text_prompt,
                exclude_prompt=exclude_prompt,
            )
            backend_name = "florence2+hq_sam"
        else:
            detections = self.detect_text_boxes(
                image_rgb,
                text_prompt=text_prompt,
                exclude_prompt=exclude_prompt,
                conf=conf,
            )
            backend_name = "yoloe+hq_sam"

        boxes = [b for b, _, _ in detections]
        mask = self.segment_from_boxes(image_rgb, boxes, backend="hq_sam", hq_token_only=hq_token_only)
        elapsed = round(time.perf_counter() - t0, 4)

        binary_mask = mask >= threshold
        cutout_rgba = make_cutout_rgba(
            image_pil,
            mask,
            use_refine_fg=refine_fg,
            device=self.config.device,
        )
        overlay = render_overlay(image_rgb, mask)
        for box, lbl, sc in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 100), 2)
            label_str = lbl if detector == "florence2" else f"{lbl} {sc:.2f}"
            cv2.putText(
                overlay,
                label_str,
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 100),
                2,
            )

        return {
            "mask": mask,
            "binary_mask": binary_mask,
            "cutout_rgba": cutout_rgba,
            "overlay": overlay,
            "detections": detections,
            "meta": {
                "mode": "text_prompt",
                "backend": backend_name,
                "text_prompt": text_prompt,
                "exclude_prompt": exclude_prompt,
                "num_detections": len(detections),
                "device": self.config.device,
                "inference_time_s": elapsed,
                "size": image_pil.size,
            },
        }

    def _run_birefnet(
        self,
        image_pil: Image.Image,
        input_size: tuple[int, int] | None = None,
        model_id: str | None = None,
    ) -> np.ndarray:
        model = self.load_birefnet(model_id=model_id)
        target_size = input_size or self.config.birefnet_input_size
        orig_w, orig_h = image_pil.size

        tfm = transforms.Compose(
            [
                transforms.Resize(target_size),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        tensor = tfm(image_pil).unsqueeze(0).to(self.config.device)

        use_amp = self.config.device == "cuda" and self.config.use_fp16
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if use_amp
            else nullcontext()
        )
        with amp_ctx, torch.no_grad():
            preds = model(tensor)[-1].sigmoid().to(torch.float32)

        pred_resized = torch.nn.functional.interpolate(
            preds,
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        )
        mask = pred_resized.squeeze().cpu().numpy().astype(np.float32)
        return np.clip(mask, 0.0, 1.0)

    def _run_sam_family(
        self,
        image_rgb: np.ndarray,
        backend: str,
        box: list[float] | np.ndarray | None = None,
        points: list[list[float]] | np.ndarray | None = None,
        point_labels: list[int] | np.ndarray | None = None,
        hq_token_only: bool = True,
    ) -> np.ndarray:
        predictor = self.load_hq_sam() if backend == "hq_sam" else self.load_sam()
        predictor.set_image(image_rgb)

        box_arr = np.asarray(box, dtype=np.float32) if box is not None else None
        pts_arr = np.asarray(points, dtype=np.float32) if points is not None else None
        lbl_arr = None
        if pts_arr is not None:
            if point_labels is None:
                lbl_arr = np.ones(len(pts_arr), dtype=np.int32)
            else:
                lbl_arr = np.asarray(point_labels, dtype=np.int32)

        if box_arr is None and pts_arr is None:
            h, w = image_rgb.shape[:2]
            box_arr = np.array([0.0, 0.0, float(w - 1), float(h - 1)], dtype=np.float32)

        kwargs: dict[str, Any] = {
            "point_coords": pts_arr,
            "point_labels": lbl_arr,
            "box": box_arr,
            "multimask_output": False,
            "return_logits": True,
        }
        if backend == "hq_sam":
            kwargs["hq_token_only"] = hq_token_only

        with torch.no_grad():
            logits, _, _ = predictor.predict(**kwargs)

        prob = 1.0 / (1.0 + np.exp(-np.clip(logits[0].astype(np.float32), -40.0, 40.0)))
        return np.clip(prob, 0.0, 1.0).astype(np.float32)

    def segment(
        self,
        image_path: ImageInput,
        mode: str = "auto",
        box: list[float] | np.ndarray | None = None,
        points: list[list[float]] | np.ndarray | None = None,
        point_labels: list[int] | np.ndarray | None = None,
        model_name: str | None = None,
        hq_token_only: bool = True,
        refine_fg: bool = True,
        threshold: float = 0.5,
        input_size: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Run unified segmentation and return mask, binary_mask, cutout_rgba, and overlay."""
        image_pil = load_rgb_image(image_path)
        image_rgb = np.array(image_pil, dtype=np.uint8)
        t0 = time.perf_counter()

        mode_norm = mode.lower()
        if model_name is None:
            backend = "birefnet" if mode_norm == "auto" else "hq_sam"
        else:
            backend = model_name.lower()

        if mode_norm in ("box", "point", "prompt") and backend == "birefnet":
            backend = "hq_sam"

        if backend in ("birefnet", "birefnet_lite", "birefnet_general"):
            hf_id = (
                "ZhengPeng7/BiRefNet"
                if backend == "birefnet_general"
                else (
                    "ZhengPeng7/BiRefNet_lite"
                    if backend == "birefnet_lite"
                    else self.config.birefnet_model_id
                )
            )
            mask = self._run_birefnet(image_pil, input_size=input_size, model_id=hf_id)
        elif backend in ("hq_sam", "sam"):
            mask = self._run_sam_family(
                image_rgb=image_rgb,
                backend=backend,
                box=box,
                points=points,
                point_labels=point_labels,
                hq_token_only=hq_token_only,
            )
        else:
            raise ValueError(f"Unknown model_name: {model_name}")

        elapsed = round(time.perf_counter() - t0, 4)
        binary_mask = mask >= threshold
        cutout_rgba = make_cutout_rgba(
            image_pil,
            mask,
            use_refine_fg=refine_fg,
            device=self.config.device,
        )
        overlay = render_overlay(image_rgb, mask, box=box, points=points, point_labels=point_labels)

        return {
            "mask": mask,
            "binary_mask": binary_mask,
            "cutout_rgba": cutout_rgba,
            "overlay": overlay,
            "meta": {
                "mode": mode_norm,
                "backend": backend,
                "device": self.config.device,
                "fp16": self.config.use_fp16,
                "inference_time_s": elapsed,
                "size": image_pil.size,
            },
        }


_DEFAULT_PIPELINE: SegmentationPipeline | None = None


def get_pipeline() -> SegmentationPipeline:
    """Return a shared singleton SegmentationPipeline instance."""
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None:
        _DEFAULT_PIPELINE = SegmentationPipeline()
    return _DEFAULT_PIPELINE


def segment(
    image_path: ImageInput,
    mode: str = "auto",
    box: list[float] | np.ndarray | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience entry point matching `segment(image_path, mode='auto'|'box', box=None)`."""
    return get_pipeline().segment(image_path=image_path, mode=mode, box=box, **kwargs)


def save_outputs(result: dict[str, Any], out_dir: str | Path, stem: str) -> dict[str, Path]:
    """Save mask, RGBA cutout, and overlay PNGs to `out_dir`."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    mask_u8 = np.round(np.clip(result["mask"], 0.0, 1.0) * 255.0).astype(np.uint8)
    mask_file = out_path / f"{stem}_mask.png"
    cutout_file = out_path / f"{stem}_cutout.png"
    overlay_file = out_path / f"{stem}_overlay.png"

    Image.fromarray(mask_u8, mode="L").save(mask_file)
    Image.fromarray(result["cutout_rgba"], mode="RGBA").save(cutout_file)
    Image.fromarray(result["overlay"], mode="RGB").save(overlay_file)
    return {"mask": mask_file, "cutout": cutout_file, "overlay": overlay_file}


def _auto_foreground_box(mask: np.ndarray, pad: int = 8) -> list[int]:
    """Derive a bounding box [x1, y1, x2, y2] from a foreground mask."""
    h, w = mask.shape
    ys, xs = np.where(mask >= 0.5)
    if len(xs) == 0 or len(ys) == 0:
        return [int(w * 0.1), int(h * 0.1), int(w * 0.9), int(h * 0.9)]
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w - 1, int(xs.max()) + pad)
    y2 = min(h - 1, int(ys.max()) + pad)
    return [x1, y1, x2, y2]


def _make_labeled_tile(img_rgb: np.ndarray, label: str, tile_w: int, tile_h: int) -> Image.Image:
    pil = Image.fromarray(img_rgb).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
    header_h = 36
    canvas = Image.new("RGB", (tile_w, tile_h + header_h), (24, 24, 28))
    canvas.paste(pil, (0, header_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((10, 10), label, fill=(240, 240, 245), font=font)
    return canvas


def create_comparison_grid(
    image_path: ImageInput,
    box: list[float] | np.ndarray | None = None,
    out_path: str | Path | None = None,
    tile_width: int = 400,
) -> Image.Image:
    """Create a 4-panel comparison grid: Input (+Box) | Plain SAM | HQ-SAM | BiRefNet."""
    pipe = get_pipeline()
    image_pil = load_rgb_image(image_path)
    orig_w, orig_h = image_pil.size
    image_rgb = np.array(image_pil, dtype=np.uint8)

    res_biref = pipe.segment(image_pil, mode="auto", model_name="birefnet", refine_fg=False)
    prompt_box = list(box) if box is not None else _auto_foreground_box(res_biref["mask"])
    res_sam = pipe.segment(image_pil, mode="box", box=prompt_box, model_name="sam", refine_fg=False)
    res_hq = pipe.segment(image_pil, mode="box", box=prompt_box, model_name="hq_sam", refine_fg=False)

    input_vis = image_rgb.copy()
    x1, y1, x2, y2 = [int(round(v)) for v in prompt_box]
    cv2.rectangle(input_vis, (x1, y1), (x2, y2), (0, 255, 100), thickness=max(2, min(orig_h, orig_w) // 150))

    tile_h = max(120, int(round(tile_width * orig_h / orig_w)))
    tiles = [
        _make_labeled_tile(input_vis, "Input + Box Prompt", tile_width, tile_h),
        _make_labeled_tile(
            res_sam["overlay"],
            f"Plain SAM ({res_sam['meta']['inference_time_s']:.2f}s)",
            tile_width,
            tile_h,
        ),
        _make_labeled_tile(
            res_hq["overlay"],
            f"HQ-SAM ({res_hq['meta']['inference_time_s']:.2f}s)",
            tile_width,
            tile_h,
        ),
        _make_labeled_tile(
            res_biref["overlay"],
            f"BiRefNet ({res_biref['meta']['inference_time_s']:.2f}s)",
            tile_width,
            tile_h,
        ),
    ]

    grid = Image.new("RGB", (tile_width * len(tiles), tile_h + 36), (16, 16, 20))
    for i, t in enumerate(tiles):
        grid.paste(t, (i * tile_width, 0))

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        grid.save(out_p)
    return grid
