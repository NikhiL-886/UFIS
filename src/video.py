"""Frame-by-frame video segmentation using BiRefNet (no temporal smoothing)."""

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


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    max_frames: int | None = None,
    bg_color: tuple[int, int, int] = (20, 170, 80),
    refine_fg: bool = False,
) -> dict[str, Any]:
    """Process a video clip frame-by-frame and save cutout MP4 + average FPS.

    Limitation: frames are segmented independently without temporal consistency
    or optical-flow propagation across frames.
    """
    in_path = Path(input_path)
    out_path = Path(output_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input video not found: {in_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {in_path}")

    fps_src = cap.get(cv2.CAP_PROP_FPS)
    if not fps_src or fps_src <= 0:
        fps_src = 24.0

    pipe = get_pipeline()
    pipe.load_birefnet()

    frames_out: list[np.ndarray] = []
    infer_time = 0.0
    frame_idx = 0

    try:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            # Ensure even dimensions for libx264 compatibility.
            h, w = frame_rgb.shape[:2]
            even_h = h - (h % 2)
            even_w = w - (w % 2)
            if even_h != h or even_w != w:
                frame_rgb = frame_rgb[:even_h, :even_w]

            t0 = time.perf_counter()
            res = pipe.segment(
                Image.fromarray(frame_rgb),
                mode="auto",
                model_name="birefnet",
                refine_fg=refine_fg,
            )
            infer_time += time.perf_counter() - t0

            comp = _composite_cutout(frame_rgb, res["mask"], bg_color=bg_color)
            frames_out.append(comp)
            frame_idx += 1
    finally:
        cap.release()

    if not frames_out:
        raise RuntimeError(f"No frames could be read from {in_path}")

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

    avg_fps = round(len(frames_out) / infer_time, 2) if infer_time > 0 else 0.0
    return {
        "input_path": str(in_path),
        "output_path": str(out_path),
        "num_frames": len(frames_out),
        "fps_source": round(float(fps_src), 2),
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
    args = parser.parse_args()

    stats = process_video(
        input_path=args.input,
        output_path=args.output,
        max_frames=args.max_frames,
        refine_fg=args.refine_fg,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
