"""Text-prompted video segmentation pipeline integrating Grounding DINO + SAM 2.1."""

from __future__ import annotations

import gc
import importlib.metadata
import json
import shutil
import tempfile
import time
import uuid
import zipfile
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image
import torch

from .config import OUTPUTS_DIR, RuntimeConfig, detect_hardware
from .grounding import get_grounding_detector
from .prompt_parser import format_for_grounding, parse


MAX_UNBOUNDED_FRAMES = 1800

_PALETTE: list[tuple[int, int, int]] = [
    (46, 204, 113),   # emerald
    (52, 152, 219),   # sky blue
    (231, 76, 60),    # coral red
    (241, 196, 15),   # amber
    (155, 89, 182),   # violet
    (26, 188, 156),   # turquoise
    (230, 126, 34),   # orange
    (236, 64, 122),   # pink
]


def _color_for_id(obj_id: int) -> tuple[int, int, int]:
    return _PALETTE[(obj_id - 1) % len(_PALETTE)]


def _mask_to_box(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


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


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def _nms_detections(
    boxes: np.ndarray,
    scores: list[float],
    phrases: list[str],
    iou_thresh: float = 0.70,
) -> tuple[np.ndarray, list[float], list[str]]:
    """Suppress highly overlapping duplicate detections within the same keyframe."""
    if len(boxes) <= 1:
        return boxes, scores, phrases
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    kept: list[int] = []
    for idx in order:
        cand = boxes[idx].tolist()
        if any(_box_iou(cand, boxes[k].tolist()) >= iou_thresh for k in kept):
            continue
        kept.append(idx)
    return boxes[kept], [scores[i] for i in kept], [phrases[i] for i in kept]


def _autocast_ctx(device: str):
    if device != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


_SAM2_VIDEO_PREDICTOR = None


def get_sam2_video_predictor(config: RuntimeConfig | None = None):
    """Load and cache SAM 2.1 video predictor once."""
    global _SAM2_VIDEO_PREDICTOR
    cfg = config or RuntimeConfig.auto()
    if _SAM2_VIDEO_PREDICTOR is None:
        from sam2.build_sam import build_sam2_video_predictor

        if not cfg.sam2_checkpoint.exists():
            raise FileNotFoundError(
                f"SAM 2.1 checkpoint missing at {cfg.sam2_checkpoint}. Run `make setup` first."
            )
        _SAM2_VIDEO_PREDICTOR = build_sam2_video_predictor(
            cfg.sam2_config,
            str(cfg.sam2_checkpoint),
            device=cfg.device,
        )
    _SAM2_VIDEO_PREDICTOR.to(cfg.device)
    return _SAM2_VIDEO_PREDICTOR


def _extract_frames(
    video_path: Path,
    temp_dir: Path,
    max_resolution: int = 960,
    max_frames: int | None = None,
    stride: int = 1,
) -> dict[str, Any]:
    """Extract video frames as JPEGs (longer side <= max_resolution) and preserve original dimensions."""
    if not video_path.exists():
        raise FileNotFoundError(f"Input video file not found: {video_path}")
    if stride < 1:
        raise ValueError(f"--stride must be >= 1, got {stride}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unreadable or corrupted video file: {video_path}")

    fps_src = cap.get(cv2.CAP_PROP_FPS)
    if not fps_src or fps_src <= 0:
        fps_src = 24.0
    raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_frames is None and raw_total > 0 and (raw_total // stride) > MAX_UNBOUNDED_FRAMES:
        cap.release()
        raise ValueError(
            f"Video has {raw_total} frames (~{raw_total // stride} at stride={stride}), exceeding the "
            f"safety limit of {MAX_UNBOUNDED_FRAMES}. Pass --max-frames or a larger --stride."
        )

    orig_frames: list[np.ndarray] = []
    frame_files: list[Path] = []
    orig_w = orig_h = proc_w = proc_h = 0
    raw_idx = 0

    try:
        while True:
            if max_frames is not None and len(orig_frames) >= max_frames:
                break
            if max_frames is None and len(orig_frames) >= MAX_UNBOUNDED_FRAMES:
                raise ValueError(
                    f"Video exceeded {MAX_UNBOUNDED_FRAMES} extracted frames. Pass --max-frames or a higher --stride."
                )
            ok, bgr = cap.read()
            if not ok:
                break
            if raw_idx % stride != 0:
                raw_idx += 1
                continue
            raw_idx += 1

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            even_h, even_w = h - (h % 2), w - (w % 2)
            if even_h != h or even_w != w:
                rgb = rgb[:even_h, :even_w]
                h, w = even_h, even_w

            if orig_w == 0:
                orig_w, orig_h = w, h
                longer = max(w, h)
                if longer > max_resolution:
                    scale = max_resolution / float(longer)
                    proc_w = max(2, int(round(w * scale)) // 2 * 2)
                    proc_h = max(2, int(round(h * scale)) // 2 * 2)
                else:
                    proc_w, proc_h = w, h

            if (proc_w, proc_h) != (w, h):
                proc_rgb = cv2.resize(rgb, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            else:
                proc_rgb = rgb

            out_jpg = temp_dir / f"{len(frame_files):05d}.jpg"
            cv2.imwrite(str(out_jpg), cv2.cvtColor(proc_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            frame_files.append(out_jpg)
            orig_frames.append(rgb)
    finally:
        cap.release()

    if not orig_frames:
        raise RuntimeError(f"No readable frames found in video: {video_path}")

    return {
        "orig_frames": orig_frames,
        "frame_files": frame_files,
        "orig_size": (orig_w, orig_h),
        "proc_size": (proc_w, proc_h),
        "fps_effective": round(float(fps_src) / float(stride), 3),
        "fps_source": round(float(fps_src), 3),
    }


def _refine_object_mask(
    frame_rgb: np.ndarray,
    mask_bool: np.ndarray,
    method: str,
    pad: int = 12,
) -> np.ndarray:
    """Optionally refine a single tracked object's mask on an RGB crop via HQ-SAM or BiRefNet."""
    if method == "none" or not mask_bool.any():
        return mask_bool

    from .pipeline import get_pipeline

    box = _mask_to_box(mask_bool)
    if box is None:
        return mask_bool
    h, w = frame_rgb.shape[:2]
    x1 = max(0, int(box[0]) - pad)
    y1 = max(0, int(box[1]) - pad)
    x2 = min(w, int(box[2]) + pad + 1)
    y2 = min(h, int(box[3]) + pad + 1)
    if (x2 - x1) < 8 or (y2 - y1) < 8:
        return mask_bool

    crop_rgb = frame_rgb[y1:y2, x1:x2]
    pipe = get_pipeline()
    if method == "hqsam":
        rel_box = [
            float(box[0] - x1),
            float(box[1] - y1),
            float(box[2] - x1),
            float(box[3] - y1),
        ]
        res = pipe.segment(crop_rgb, mode="box", box=rel_box, model_name="hq_sam", refine_fg=False)
    elif method == "birefnet":
        res = pipe.segment(crop_rgb, mode="auto", model_name="birefnet", refine_fg=False)
    else:
        raise ValueError(f"Unsupported refine method '{method}'. Choose none|hqsam|birefnet.")

    refined_crop = res["binary_mask"]
    # Guard against empty refinement wipes: fall back to SAM 2 mask if refined crop drops >95% area.
    orig_crop_area = int(mask_bool[y1:y2, x1:x2].sum())
    if orig_crop_area > 0 and refined_crop.sum() < 0.05 * orig_crop_area:
        return mask_bool

    out = np.zeros_like(mask_bool, dtype=bool)
    out[y1:y2, x1:x2] = refined_crop
    return out


def _write_mp4(frames_rgb: list[np.ndarray], out_path: Path, fps: float) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with imageio.get_writer(str(out_path), fps=float(fps), codec="libx264") as writer:
            for frm in frames_rgb:
                writer.append_data(frm)
    except Exception:
        h, w = frames_rgb[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
        for frm in frames_rgb:
            vw.write(cv2.cvtColor(frm, cv2.COLOR_RGB2BGR))
        vw.release()


def _render_frame_outputs(
    frame_rgb: np.ndarray,
    frame_masks: dict[int, np.ndarray],
    id_to_phrase: dict[int, str],
    neutral_bg: tuple[int, int, int] = (32, 36, 44),
) -> tuple[np.ndarray, np.ndarray]:
    """Render color-coded overlay frame + neutral-background cutout frame."""
    overlay = frame_rgb.astype(np.float32).copy()
    union_fg = np.zeros(frame_rgb.shape[:2], dtype=bool)

    for obj_id in sorted(frame_masks.keys()):
        m = frame_masks[obj_id]
        if not m.any():
            continue
        union_fg |= m
        color = np.array(_color_for_id(obj_id), dtype=np.float32)
        overlay[m] = overlay[m] * 0.55 + color * 0.45

    overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)
    for obj_id in sorted(frame_masks.keys()):
        m = frame_masks[obj_id]
        box = _mask_to_box(m)
        if box is None:
            continue
        c_rgb = _color_for_id(obj_id)
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(overlay_u8, (x1, y1), (x2, y2), c_rgb, 2)
        phrase = id_to_phrase.get(obj_id, "object")
        label = f"ID {obj_id}: {phrase}"
        cv2.putText(
            overlay_u8,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            c_rgb,
            2,
        )

    cutout = np.empty_like(frame_rgb)
    cutout[:, :] = np.array(neutral_bg, dtype=np.uint8)
    if union_fg.any():
        cutout[union_fg] = frame_rgb[union_fg]
    return overlay_u8, cutout


def run_text_video(
    input_path: str | Path,
    prompt: str,
    output_dir: str | Path | None = None,
    box_threshold: float = 0.35,
    text_threshold: float = 0.25,
    redetect_every: int = 30,
    max_frames: int | None = None,
    max_resolution: int = 960,
    stride: int = 1,
    refine: str = "none",
    parser: str = "rules",
    chunk_size: int = 120,
    chunk_overlap: int = 4,
    iou_match_threshold: float = 0.45,
) -> dict[str, Any]:
    """Run Grounding DINO + SAM 2.1 text-prompted multi-object tracking on a video."""
    t_total0 = time.perf_counter()
    if redetect_every < 1:
        raise ValueError(f"--redetect-every must be >= 1, got {redetect_every}")
    if refine not in ("none", "hqsam", "birefnet"):
        raise ValueError(f"Unsupported --refine '{refine}'. Choose none|hqsam|birefnet.")

    phrases = parse(prompt, parser=parser)
    grounding_text = format_for_grounding(phrases)

    hw = detect_hardware()
    cfg = RuntimeConfig.auto()
    if cfg.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    in_path = Path(input_path)
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    out_root = Path(output_dir) if output_dir else (OUTPUTS_DIR / "text_video" / run_id)
    masks_dir = out_root / "masks"
    out_root.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    temp_root = Path(tempfile.mkdtemp(prefix="ufis_tv_"))
    try:
        t0 = time.perf_counter()
        extracted = _extract_frames(
            in_path,
            temp_dir=temp_root,
            max_resolution=max_resolution,
            max_frames=max_frames,
            stride=stride,
        )
        extract_s = round(time.perf_counter() - t0, 3)

        orig_frames: list[np.ndarray] = extracted["orig_frames"]
        frame_files: list[Path] = extracted["frame_files"]
        orig_w, orig_h = extracted["orig_size"]
        proc_w, proc_h = extracted["proc_size"]
        num_frames = len(orig_frames)

        gd = get_grounding_detector()
        predictor = get_sam2_video_predictor(cfg)

        # Build chunk ranges [start, end) with overlap for bounded VRAM on long videos.
        if num_frames <= chunk_size:
            chunks = [(0, num_frames)]
        else:
            chunks = []
            step_chunk = max(1, chunk_size - chunk_overlap)
            start = 0
            while start < num_frames:
                end = min(num_frames, start + chunk_size)
                chunks.append((start, end))
                if end == num_frames:
                    break
                start += step_chunk

        per_frame_masks_proc: dict[int, dict[int, np.ndarray]] = {i: {} for i in range(num_frames)}
        id_to_phrase: dict[int, str] = {}
        id_scores: dict[int, list[float]] = {}
        next_obj_id = 1
        keyframe_detections: list[dict[str, Any]] = []
        grounding_s = 0.0
        sam2_s = 0.0

        try:
            for c_idx, (c_start, c_end) in enumerate(chunks):
                chunk_dir = temp_root if (c_start == 0 and c_end == num_frames) else (temp_root / f"chunk_{c_idx}")
                if chunk_dir != temp_root:
                    chunk_dir.mkdir(parents=True, exist_ok=True)
                    for local_i, global_i in enumerate(range(c_start, c_end)):
                        dst = chunk_dir / f"{local_i:05d}.jpg"
                        if not dst.exists():
                            shutil.copy2(frame_files[global_i], dst)

                chunk_len = c_end - c_start
                # Keyframes across this chunk.
                keyframes_global = sorted(
                    {
                        gf
                        for gf in range(c_start, c_end)
                        if gf % redetect_every == 0
                    }
                    | {c_start}
                )

                with torch.inference_mode(), _autocast_ctx(cfg.device):
                    t_sam0 = time.perf_counter()
                    inference_state = predictor.init_state(
                        video_path=str(chunk_dir),
                        offload_video_to_cpu=True,
                        offload_state_to_cpu=True,
                    )
                    sam2_s += time.perf_counter() - t_sam0

                    # Re-seed masks carried over from previous chunk's overlap frame.
                    seeded_from_prev: dict[int, np.ndarray] = {}
                    if c_idx > 0:
                        for oid, prev_m in per_frame_masks_proc.get(c_start, {}).items():
                            if prev_m.any():
                                seeded_from_prev[oid] = prev_m

                    for kf_pos, g_kf in enumerate(keyframes_global):
                        l_kf = g_kf - c_start
                        next_g_kf = keyframes_global[kf_pos + 1] if kf_pos + 1 < len(keyframes_global) else c_end
                        track_span = max(0, (next_g_kf - g_kf))

                        # Pass 1: Run Grounding DINO on keyframe g_kf (at proc resolution to match SAM 2).
                        t_gd0 = time.perf_counter()
                        kf_img = Image.open(frame_files[g_kf]).convert("RGB")
                        det_res = gd.detect(
                            kf_img,
                            phrases=phrases,
                            box_threshold=box_threshold,
                            text_threshold=text_threshold,
                        )
                        det_boxes, det_scores, det_phrases = _nms_detections(
                            det_res.boxes, det_res.scores, det_res.phrases, iou_thresh=0.70
                        )
                        grounding_s += time.perf_counter() - t_gd0

                        keyframe_detections.append(
                            {
                                "frame_idx": g_kf,
                                "boxes": [[round(v, 2) for v in b] for b in det_boxes.tolist()],
                                "scores": det_scores,
                                "phrases": det_phrases,
                            }
                        )

                        # Offload Grounding DINO before SAM 2 propagation to save VRAM.
                        gd.offload_to_cpu()

                        t_sam_step = time.perf_counter()
                        active_masks_at_kf = dict(per_frame_masks_proc.get(g_kf, {}))
                        if l_kf == 0 and seeded_from_prev:
                            active_masks_at_kf.update(seeded_from_prev)

                        existing_boxes: dict[int, list[float]] = {}
                        for oid, m_bool in active_masks_at_kf.items():
                            bx = _mask_to_box(m_bool)
                            if bx is not None:
                                existing_boxes[oid] = bx

                        new_objects: list[tuple[int, np.ndarray, float, str]] = []
                        matched_ids: set[int] = set()

                        for det_box, det_score, det_phrase in zip(det_boxes, det_scores, det_phrases):
                            det_list = det_box.tolist()
                            best_oid = None
                            best_iou = 0.0
                            for oid, e_box in existing_boxes.items():
                                iou_val = _box_iou(det_list, e_box)
                                if iou_val > best_iou:
                                    best_iou = iou_val
                                    best_oid = oid

                            if best_oid is not None and best_iou >= iou_match_threshold:
                                matched_ids.add(best_oid)
                                id_scores.setdefault(best_oid, []).append(det_score)
                            else:
                                oid = next_obj_id
                                next_obj_id += 1
                                id_to_phrase[oid] = det_phrase
                                id_scores[oid] = [det_score]
                                new_objects.append((oid, det_box, det_score, det_phrase))

                        # Backward propagate newly discovered objects so their earlier visible frames are covered.
                        if new_objects and l_kf > 0:
                            predictor.reset_state(inference_state)
                            for oid, det_box, _, _ in new_objects:
                                predictor.add_new_points_or_box(
                                    inference_state=inference_state,
                                    frame_idx=l_kf,
                                    obj_id=oid,
                                    box=det_box,
                                )
                            for out_l, out_ids, out_logits in predictor.propagate_in_video(
                                inference_state,
                                start_frame_idx=l_kf,
                                max_frame_num_to_track=l_kf,
                                reverse=True,
                            ):
                                out_g = c_start + int(out_l)
                                for i, oid in enumerate(out_ids):
                                    m_bool = (out_logits[i, 0] > 0.0).detach().cpu().numpy()
                                    if m_bool.any():
                                        per_frame_masks_proc[out_g][int(oid)] = m_bool

                        # Re-seed active + new objects at l_kf and propagate forward to next keyframe.
                        has_any = bool(active_masks_at_kf) or bool(new_objects)
                        if has_any:
                            need_reset = (l_kf > 0) or bool(seeded_from_prev)
                            if need_reset:
                                predictor.reset_state(inference_state)
                                for oid, m_bool in active_masks_at_kf.items():
                                    if m_bool.any():
                                        predictor.add_new_mask(
                                            inference_state=inference_state,
                                            frame_idx=l_kf,
                                            obj_id=oid,
                                            mask=m_bool,
                                        )
                                for oid, det_box, _, _ in new_objects:
                                    predictor.add_new_points_or_box(
                                        inference_state=inference_state,
                                        frame_idx=l_kf,
                                        obj_id=oid,
                                        box=det_box,
                                    )
                            else:
                                # Frame 0 initial seed.
                                for oid, det_box, _, _ in new_objects:
                                    _, out_ids, out_logits = predictor.add_new_points_or_box(
                                        inference_state=inference_state,
                                        frame_idx=l_kf,
                                        obj_id=oid,
                                        box=det_box,
                                    )
                                    for i, r_oid in enumerate(out_ids):
                                        m_bool = (out_logits[i, 0] > 0.0).detach().cpu().numpy()
                                        per_frame_masks_proc[g_kf][int(r_oid)] = m_bool

                            if l_kf < chunk_len - 1:
                                fwd_span = min(track_span, (chunk_len - 1) - l_kf)
                                for out_l, out_ids, out_logits in predictor.propagate_in_video(
                                    inference_state,
                                    start_frame_idx=l_kf,
                                    max_frame_num_to_track=fwd_span,
                                    reverse=False,
                                ):
                                    out_g = c_start + int(out_l)
                                    for i, oid in enumerate(out_ids):
                                        m_bool = (out_logits[i, 0] > 0.0).detach().cpu().numpy()
                                        per_frame_masks_proc[out_g][int(oid)] = m_bool

                        sam2_s += time.perf_counter() - t_sam_step

                    predictor.reset_state(inference_state)
                    gc.collect()
                    if cfg.device == "cuda":
                        torch.cuda.empty_cache()

        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(
                "CUDA out of memory during text-prompted video segmentation. "
                "Try lowering --max-res (e.g., 640 or 480), increasing --stride (e.g., 2), or reducing --max-frames."
            ) from exc

        # Offload SAM 2 before optional edge refinement / rendering.
        if cfg.device == "cuda":
            predictor.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

        # Upsample masks to original resolution and apply optional edge refinement.
        t_ref0 = time.perf_counter()
        final_masks: dict[int, dict[int, np.ndarray]] = {i: {} for i in range(num_frames)}
        for f_idx in range(num_frames):
            for oid, m_proc in per_frame_masks_proc[f_idx].items():
                if not m_proc.any():
                    continue
                if (proc_w, proc_h) != (orig_w, orig_h):
                    m_orig = cv2.resize(
                        m_proc.astype(np.uint8),
                        (orig_w, orig_h),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                else:
                    m_orig = m_proc.astype(bool)
                if refine != "none":
                    m_orig = _refine_object_mask(orig_frames[f_idx], m_orig, method=refine)
                if m_orig.any():
                    final_masks[f_idx][oid] = m_orig
        refine_s = round(time.perf_counter() - t_ref0, 3)

        # Build track summary and save per-frame per-ID PNG masks + rendered MP4s.
        t_ren0 = time.perf_counter()
        track_frames: dict[int, list[int]] = {}
        overlay_frames: list[np.ndarray] = []
        cutout_frames: list[np.ndarray] = []

        for f_idx in range(num_frames):
            f_masks = final_masks[f_idx]
            for oid, m_bool in f_masks.items():
                track_frames.setdefault(oid, []).append(f_idx)
                mask_file = masks_dir / f"frame_{f_idx:05d}_id_{oid}.png"
                Image.fromarray((m_bool.astype(np.uint8)) * 255, mode="L").save(mask_file)

            ov, co = _render_frame_outputs(orig_frames[f_idx], f_masks, id_to_phrase)
            overlay_frames.append(ov)
            cutout_frames.append(co)

        overlay_path = out_root / "overlay.mp4"
        cutout_path = out_root / "cutout.mp4"
        fps_out = float(extracted["fps_effective"])
        _write_mp4(overlay_frames, overlay_path, fps_out)
        _write_mp4(cutout_frames, cutout_path, fps_out)

        masks_zip_path = out_root / "masks.zip"
        with zipfile.ZipFile(masks_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for mp in sorted(masks_dir.glob("*.png")):
                zf.write(mp, arcname=mp.name)
        render_s = round(time.perf_counter() - t_ren0, 3)

        tracks_summary: list[dict[str, Any]] = []
        for oid in sorted(track_frames.keys()):
            flist = track_frames[oid]
            sc_list = id_scores.get(oid, [0.0])
            tracks_summary.append(
                {
                    "id": oid,
                    "phrase": id_to_phrase.get(oid, "object"),
                    "first_frame": min(flist),
                    "last_frame": max(flist),
                    "num_frames": len(flist),
                    "mean_confidence": round(float(sum(sc_list) / len(sc_list)), 4),
                }
            )

        total_s = round(time.perf_counter() - t_total0, 3)
        avg_fps = round(num_frames / total_s, 2) if total_s > 0 else 0.0
        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated() / (1024**3), 3)
            if cfg.device == "cuda"
            else 0.0
        )

        if not tracks_summary:
            status = "no_detections"
            message = (
                f"No objects matched prompt '{prompt}' (parsed: {phrases}) at "
                f"box_threshold={box_threshold}, text_threshold={text_threshold}. "
                "Try a simpler noun phrase (e.g. 'dog' instead of 'the small brown dog on the left') "
                "or lower the detection thresholds."
            )
        else:
            status = "ok"
            message = f"Tracked {len(tracks_summary)} object(s) across {num_frames} frames at {avg_fps} FPS."

        result: dict[str, Any] = {
            "run_id": out_root.name,
            "status": status,
            "message": message,
            "input_path": str(in_path),
            "original_prompt": prompt,
            "parsed_phrases": phrases,
            "grounding_text": grounding_text,
            "thresholds": {
                "box_threshold": float(box_threshold),
                "text_threshold": float(text_threshold),
            },
            "redetect_every": int(redetect_every),
            "stride": int(stride),
            "max_frames": max_frames,
            "max_resolution": int(max_resolution),
            "refine": refine,
            "parser": parser,
            "num_frames": num_frames,
            "orig_size": [orig_w, orig_h],
            "proc_size": [proc_w, proc_h],
            "fps_source": extracted["fps_source"],
            "fps_effective": fps_out,
            "avg_fps": avg_fps,
            "peak_vram_gb": peak_vram_gb,
            "keyframe_detections": keyframe_detections,
            "tracks": tracks_summary,
            "outputs": {
                "output_dir": str(out_root),
                "overlay_mp4": str(overlay_path),
                "cutout_mp4": str(cutout_path),
                "masks_dir": str(masks_dir),
                "masks_zip": str(masks_zip_path),
            },
            "timings": {
                "extract_s": extract_s,
                "grounding_s": round(grounding_s, 3),
                "sam2_s": round(sam2_s, 3),
                "refine_s": refine_s,
                "render_s": render_s,
                "total_s": total_s,
            },
            "hardware": hw,
            "versions": {
                "torch": torch.__version__,
                "transformers": _pkg_version("transformers"),
                "sam2": _pkg_version("sam-2"),
            },
        }
        (out_root / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
