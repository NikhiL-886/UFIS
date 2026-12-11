"""Frame-by-frame video segmentation using BiRefNet (auto) or Florence-2 VLM / YOLOE + HQ-SAM (text prompt)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image

from .pipeline import get_pipeline


def _composite_cutout(
    frame_rgb: np.ndarray,
    mask: np.ndarray,
    bg_color: tuple[int, int, int] = (20, 170, 80),
) -> np.ndarray:
    """Composite foreground over a solid background color (RGB uint8)."""
    alpha = np.clip(mask, 0.0, 1.0)[:, :, None]
    bg = np.zeros_like(frame_rgb, dtype=np.float32)
    bg[:, :, :] = np.array(bg_color, dtype=np.float32)
    comp = frame_rgb.astype(np.float32) * alpha + bg * (1.0 - alpha)
    return np.clip(comp, 0, 255).astype(np.uint8)


def _composite_spotlight(
    frame_rgb: np.ndarray,
    mask: np.ndarray,
    detections: list[tuple[list[float], str, float]] | None = None,
    tint_color: tuple[int, int, int] = (30, 200, 240),
) -> np.ndarray:
    """Dim non-target regions and highlight the segmented target with optional boxes."""
    alpha = np.clip(mask, 0.0, 1.0)[:, :, None]
    f = frame_rgb.astype(np.float32)
    tint = np.array(tint_color, dtype=np.float32).reshape(1, 1, 3)
    bg_dim = f * 0.30
    fg_lit = f * 0.65 + tint * 0.35
    out = np.clip(bg_dim * (1.0 - alpha) + fg_lit * alpha, 0, 255).astype(np.uint8)

    if detections:
        for box, lbl, sc in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 110), 2)
            label_str = lbl if sc >= 0.999 else f"{lbl} {sc:.2f}"
            cv2.putText(
                out,
                label_str,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 110),
                2,
            )
    return out


def _read_video_frames(in_path: Path, max_frames: int | None) -> tuple[list[np.ndarray], float]:
    """Read RGB frames with even dimensions for H.264 compatibility."""
    if not in_path.exists():
        raise FileNotFoundError(f"Input video not found: {in_path}")
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {in_path}")

    fps_src = cap.get(cv2.CAP_PROP_FPS)
    if not fps_src or fps_src <= 0:
        fps_src = 24.0

    frames: list[np.ndarray] = []
    try:
        while True:
            if max_frames is not None and len(frames) >= max_frames:
                break
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            h, w = frame_rgb.shape[:2]
            even_h = h - (h % 2)
            even_w = w - (w % 2)
            if even_h != h or even_w != w:
                frame_rgb = frame_rgb[:even_h, :even_w]
            frames.append(frame_rgb)
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"No frames could be read from {in_path}")
    return frames, float(fps_src)


def _write_mp4(frames_out: list[np.ndarray], out_path: Path, fps_src: float) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with imageio.get_writer(str(out_path), fps=float(fps_src), codec="libx264") as writer:
            for frm in frames_out:
                writer.append_data(frm)
    except Exception:
        h_out, w_out = frames_out[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(out_path), fourcc, float(fps_src), (w_out, h_out))
        for frm in frames_out:
            vw.write(cv2.cvtColor(frm, cv2.COLOR_RGB2BGR))
        vw.release()


def process_video_text(
    input_path: str | Path,
    output_path: str | Path,
    text_prompt: str,
    exclude_prompt: str | None = None,
    conf: float = 0.20,
    max_frames: int | None = None,
    output_style: str = "overlay",
    bg_color: tuple[int, int, int] = (20, 170, 80),
    detector: str = "florence2",
) -> dict[str, Any]:
    """Segment video frames matching `text_prompt` using two-pass VLM/detector + HQ-SAM."""
    in_path = Path(input_path)
    out_path = Path(output_path)
    frames_rgb, fps_src = _read_video_frames(in_path, max_frames=max_frames)

    pipe = get_pipeline()
    targets = pipe._parse_prompt_classes(text_prompt)
    if not targets:
        raise ValueError("Provide a non-empty text prompt (e.g., 'police officer in helmet').")
    excludes = pipe._parse_prompt_classes(exclude_prompt)

    t0 = time.perf_counter()
    # Pass 1: Keep Florence-2 VLM (or YOLOE) on GPU across all frames for text-to-box grounding.
    if detector == "florence2":
        per_frame_dets = [
            pipe.detect_vlm_boxes(frm, text_prompt=text_prompt, exclude_prompt=exclude_prompt)
            for frm in frames_rgb
        ]
    else:
        per_frame_dets = [pipe._run_yoloe_classes(frm, targets, conf=conf) for frm in frames_rgb]
        if excludes:
            excl_conf = max(0.12, conf * 0.75)
            per_frame_excl = [pipe._run_yoloe_classes(frm, excludes, conf=excl_conf) for frm in frames_rgb]
            filtered: list[list[tuple[list[float], str, float]]] = []
            for dets, excls in zip(per_frame_dets, per_frame_excl):
                excl_boxes = [b for b, _, _ in excls]
                filtered.append(
                    [
                        (box, lbl, sc)
                        for box, lbl, sc in dets
                        if not any(pipe._box_iou(box, eb) >= 0.55 for eb in excl_boxes)
                    ]
                )
            per_frame_dets = filtered

    # Pass 2: Offload text detector and keep HQ-SAM on GPU for fine per-box segmentation.
    pipe.load_hq_sam()
    frames_out: list[np.ndarray] = []
    frames_with_detections = 0
    total_detections = 0

    for frm, dets in zip(frames_rgb, per_frame_dets):
        boxes = [b for b, _, _ in dets]
        if boxes:
            frames_with_detections += 1
            total_detections += len(boxes)
        mask = pipe.segment_from_boxes(frm, boxes, backend="hq_sam", hq_token_only=True)
        if output_style == "cutout":
            frames_out.append(_composite_cutout(frm, mask, bg_color=bg_color))
        else:
            frames_out.append(_composite_spotlight(frm, mask, detections=dets))

    infer_time = time.perf_counter() - t0
    _write_mp4(frames_out, out_path, fps_src)

    avg_fps = round(len(frames_out) / infer_time, 2) if infer_time > 0 else 0.0
    return {
        "mode": "text_prompt",
        "detector": detector,
        "text_prompt": text_prompt,
        "exclude_prompt": exclude_prompt or "",
        "output_style": output_style,
        "input_path": str(in_path),
        "output_path": str(out_path),
        "num_frames": len(frames_out),
        "frames_with_detections": frames_with_detections,
        "total_detections": total_detections,
        "fps_source": round(fps_src, 2),
        "elapsed_s": round(infer_time, 3),
        "avg_fps": avg_fps,
        "temporal_consistency": "not_handled",
    }


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    max_frames: int | None = None,
    bg_color: tuple[int, int, int] = (20, 170, 80),
    refine_fg: bool = False,
    text_prompt: str | None = None,
    exclude_prompt: str | None = None,
    conf: float = 0.20,
    output_style: str = "cutout",
    detector: str = "florence2",
) -> dict[str, Any]:
    """Process a video clip frame-by-frame and save segmented MP4 + average FPS.

    If `text_prompt` is provided, runs open-vocabulary Florence-2 VLM (or YOLOE) + HQ-SAM;
    otherwise runs automatic BiRefNet foreground segmentation.
    """
    if text_prompt and text_prompt.strip():
        return process_video_text(
            input_path=input_path,
            output_path=output_path,
            text_prompt=text_prompt.strip(),
            exclude_prompt=exclude_prompt.strip() if exclude_prompt else None,
            conf=conf,
            max_frames=max_frames,
            output_style="overlay" if output_style == "overlay" else "cutout",
            bg_color=bg_color,
            detector=detector,
        )

    in_path = Path(input_path)
    out_path = Path(output_path)
    frames_rgb, fps_src = _read_video_frames(in_path, max_frames=max_frames)

    pipe = get_pipeline()
    pipe.load_birefnet()

    frames_out: list[np.ndarray] = []
    infer_time = 0.0
    for frame_rgb in frames_rgb:
        t0 = time.perf_counter()
        res = pipe.segment(
            Image.fromarray(frame_rgb),
            mode="auto",
            model_name="birefnet",
            refine_fg=refine_fg,
        )
        infer_time += time.perf_counter() - t0
        if output_style == "overlay":
            frames_out.append(_composite_spotlight(frame_rgb, res["mask"]))
        else:
            frames_out.append(_composite_cutout(frame_rgb, res["mask"], bg_color=bg_color))

    _write_mp4(frames_out, out_path, fps_src)

    avg_fps = round(len(frames_out) / infer_time, 2) if infer_time > 0 else 0.0
    return {
        "mode": "auto",
        "input_path": str(in_path),
        "output_path": str(out_path),
        "num_frames": len(frames_out),
        "fps_source": round(fps_src, 2),
        "elapsed_s": round(infer_time, 3),
        "avg_fps": avg_fps,
        "temporal_consistency": "not_handled",
    }


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Frame-by-frame video segmentation")
    parser.add_argument("--input", required=True, help="Input video path")
    parser.add_argument("--output", required=True, help="Output MP4 path")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit frame count")
    parser.add_argument("--refine-fg", action="store_true", help="Enable foreground color refinement")
    parser.add_argument("--text-prompt", default=None, help="Optional text prompt (e.g., 'police' or 'person')")
    parser.add_argument("--exclude-prompt", default=None, help="Optional exclude text prompt")
    parser.add_argument("--conf", type=float, default=0.20, help="YOLOE detection confidence threshold")
    parser.add_argument(
        "--detector",
        choices=["florence2", "yoloe"],
        default="florence2",
        help="Text grounding backend (florence2 VLM or yoloe)",
    )
    parser.add_argument("--style", choices=["cutout", "overlay"], default="cutout", help="Output video style")
    args = parser.parse_args()

    stats = process_video(
        input_path=args.input,
        output_path=args.output,
        max_frames=args.max_frames,
        refine_fg=args.refine_fg,
        text_prompt=args.text_prompt,
        exclude_prompt=args.exclude_prompt,
        conf=args.conf,
        output_style=args.style,
        detector=args.detector,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
