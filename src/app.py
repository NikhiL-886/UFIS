"""Gradio demo app for Unified Fine Image & Text-Prompted Video Segmentation."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image

from .config import DATA_DIR, SAMPLES_DIR
from .pipeline import create_comparison_grid, get_pipeline
from .prompt_parser import parse
from .text_video import run_text_video
from .video import process_video


def _run_auto(image: np.ndarray | None, model_choice: str, refine_fg: bool):
    if image is None:
        return None, None, None, "Upload an image first."
    res = get_pipeline().segment(
        image_path=image,
        mode="auto",
        model_name=model_choice,
        refine_fg=refine_fg,
    )
    mask_rgb = np.repeat((res["mask"] * 255).astype(np.uint8)[:, :, None], 3, axis=2)
    cutout_pil = Image.fromarray(res["cutout_rgba"], mode="RGBA")
    info = (
        f"Backend: {res['meta']['backend']} | Device: {res['meta']['device']} "
        f"| FP16: {res['meta']['fp16']} | Time: {res['meta']['inference_time_s']}s"
    )
    return mask_rgb, cutout_pil, res["overlay"], info


def _draw_prompt_preview(image: np.ndarray | None, box_str: str, pts: list[list[int]], lbls: list[int]):
    if image is None:
        return None
    vis = image.copy()
    if box_str.strip():
        try:
            x1, y1, x2, y2 = [int(round(float(v))) for v in box_str.split(",")]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 100), 3)
        except Exception:
            pass
    for (px, py), lbl in zip(pts, lbls):
        color = (0, 255, 0) if lbl == 1 else (255, 50, 50)
        cv2.circle(vis, (int(px), int(py)), 6, color, -1)
        cv2.circle(vis, (int(px), int(py)), 6, (255, 255, 255), 1)
    return vis


def _on_prompt_click(
    image: np.ndarray | None,
    prompt_type: str,
    point_mode: str,
    box_str: str,
    state_clicks: list[list[int]],
    state_pts: list[list[int]],
    state_lbls: list[int],
    evt: gr.SelectData,
):
    if image is None:
        return None, box_str, state_clicks, state_pts, state_lbls

    x, y = int(evt.index[0]), int(evt.index[1])
    if prompt_type == "Box (2 clicks)":
        clicks = list(state_clicks) + [[x, y]]
        if len(clicks) > 2:
            clicks = [[x, y]]
        if len(clicks) == 2:
            x1, y1 = min(clicks[0][0], clicks[1][0]), min(clicks[0][1], clicks[1][1])
            x2, y2 = max(clicks[0][0], clicks[1][0]), max(clicks[0][1], clicks[1][1])
            box_str = f"{x1},{y1},{x2},{y2}"
        vis = _draw_prompt_preview(image, box_str, state_pts, state_lbls)
        if len(clicks) == 1:
            cv2.circle(vis, (x, y), 6, (0, 255, 100), -1)
        return vis, box_str, clicks, state_pts, state_lbls

    pts = list(state_pts) + [[x, y]]
    lbls = list(state_lbls) + [1 if point_mode == "Foreground (+)" else 0]
    vis = _draw_prompt_preview(image, box_str, pts, lbls)
    return vis, box_str, state_clicks, pts, lbls


def _clear_prompts(image: np.ndarray | None):
    return image, "", [], [], []


def _run_prompt(
    image: np.ndarray | None,
    box_str: str,
    state_pts: list[list[int]],
    state_lbls: list[int],
    model_choice: str,
    hq_token_only: bool,
):
    if image is None:
        return None, None, None, "Upload an image first."
    box = None
    if box_str.strip():
        parts = [float(v.strip()) for v in box_str.split(",")]
        if len(parts) == 4:
            box = parts
    pts = state_pts if state_pts else None
    lbls = state_lbls if state_pts else None

    res = get_pipeline().segment(
        image_path=image,
        mode="prompt",
        box=box,
        points=pts,
        point_labels=lbls,
        model_name=model_choice,
        hq_token_only=hq_token_only,
        refine_fg=False,
    )
    mask_rgb = np.repeat((res["mask"] * 255).astype(np.uint8)[:, :, None], 3, axis=2)
    cutout_pil = Image.fromarray(res["cutout_rgba"], mode="RGBA")
    info = (
        f"Backend: {res['meta']['backend']} | Box: {box} | Points: {len(pts or [])} "
        f"| Time: {res['meta']['inference_time_s']}s"
    )
    return mask_rgb, cutout_pil, res["overlay"], info


def _run_compare(image: np.ndarray | None, box_str: str):
    if image is None:
        return None, "Upload an image first."
    box = None
    if box_str.strip():
        parts = [float(v.strip()) for v in box_str.split(",")]
        if len(parts) == 4:
            box = parts
    grid = create_comparison_grid(image, box=box, out_path=None, tile_width=380)
    note = (
        "Comparison grid generated (Input+Box | Plain SAM | HQ-SAM | BiRefNet). "
        + ("Using user box." if box else "Box auto-derived from BiRefNet foreground.")
    )
    return np.array(grid), note


def _run_text_video(
    video_path: str | None,
    prompt_text: str,
    box_threshold: float,
    text_threshold: float,
    redetect_every: int,
    max_frames: int,
    max_resolution: int,
    stride: int,
    refine: str,
):
    if not video_path:
        return "", "Upload a short MP4/WebM clip first.", None, None, [], None
    try:
        parsed = parse(prompt_text)
    except Exception as exc:
        return "", f"Prompt error: {exc}", None, None, [], None

    parsed_str = ", ".join(parsed)
    try:
        res = run_text_video(
            input_path=video_path,
            prompt=prompt_text,
            box_threshold=float(box_threshold),
            text_threshold=float(text_threshold),
            redetect_every=int(redetect_every),
            max_frames=int(max_frames) if max_frames and max_frames > 0 else None,
            max_resolution=int(max_resolution),
            stride=int(stride),
            refine=refine,
        )
    except Exception as exc:
        return parsed_str, f"Error: {exc}", None, None, [], None

    rows = [
        [t["id"], t["phrase"], t["first_frame"], t["last_frame"], t["mean_confidence"]]
        for t in res["tracks"]
    ]
    status = (
        f"{res['message']} | Avg FPS: {res['avg_fps']} | Peak VRAM: {res['peak_vram_gb']} GB "
        f"| Timings(s): {res['timings']}"
    )
    return (
        parsed_str,
        status,
        res["outputs"]["overlay_mp4"],
        res["outputs"]["cutout_mp4"],
        rows,
        res["outputs"]["masks_zip"],
    )


def _run_baseline_video(video_path: str | None, max_frames: int):
    if not video_path:
        return None, "Upload a short MP4/WebM clip first."
    tmp_dir = Path(tempfile.mkdtemp(prefix="ufis_vid_"))
    out_mp4 = tmp_dir / "cutout_output.mp4"
    stats = process_video(
        input_path=video_path,
        output_path=out_mp4,
        max_frames=int(max_frames) if max_frames and max_frames > 0 else None,
        text_prompt=None,
        output_style="cutout",
    )
    summary = (
        f"Mode: BiRefNet (Auto Baseline) | Frames: {stats['num_frames']} | Source FPS: {stats['fps_source']} | "
        f"Avg Inference FPS: {stats['avg_fps']} | Elapsed: {stats['elapsed_s']}s | "
        f"Limitation: {stats['temporal_consistency']}"
    )
    return str(out_mp4), summary


def _load_text_video_examples() -> list[list]:
    json_path = DATA_DIR / "samples" / "video_prompts.json"
    if json_path.exists():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            rows = []
            for entry in data:
                vid_file = Path(entry["video"])
                if not vid_file.is_absolute():
                    vid_file = SAMPLES_DIR.parent.parent / vid_file
                if vid_file.exists():
                    for pr in entry.get("prompts", [])[:1]:
                        rows.append([str(vid_file), pr, 0.35, 0.25, 30, 150, 960, 1, "none"])
            if rows:
                return rows
        except Exception:
            pass
    default_vid = SAMPLES_DIR / "video" / "sample_clip.mp4"
    if default_vid.exists():
        return [[str(default_vid), "the boy and bicycle", 0.35, 0.25, 30, 150, 960, 1, "none"]]
    return []


def build_app() -> gr.Blocks:
    """Build the 5-tab Gradio Blocks interface."""
    with gr.Blocks(title="Unified Fine Image Segmentation") as demo:
        gr.Markdown(
            "# Unified Fine Image & Video Segmentation\n"
            "Integrating **BiRefNet** (automatic high-resolution segmentation), "
            "**HQ-SAM** & **SAM** (promptable image refinement), and "
            "**Grounding DINO + SAM 2.1** (text-prompted video tracking)."
        )

        with gr.Tab("Auto segmentation"):
            with gr.Row():
                with gr.Column(scale=1):
                    auto_in = gr.Image(type="numpy", label="Input Image")
                    auto_model = gr.Dropdown(
                        choices=["birefnet", "birefnet_lite", "birefnet_general"],
                        value="birefnet",
                        label="Model Variant",
                    )
                    auto_refine = gr.Checkbox(value=True, label="Foreground Color Refinement")
                    auto_btn = gr.Button("Segment Automatically", variant="primary")
                    auto_info = gr.Textbox(label="Run Info", interactive=False)
                with gr.Column(scale=2):
                    with gr.Row():
                        auto_mask = gr.Image(label="Mask", type="numpy")
                        auto_cutout = gr.Image(label="Cutout (RGBA)", type="pil", image_mode="RGBA")
                        auto_overlay = gr.Image(label="Overlay", type="numpy")
            auto_btn.click(
                _run_auto,
                inputs=[auto_in, auto_model, auto_refine],
                outputs=[auto_mask, auto_cutout, auto_overlay, auto_info],
            )

        with gr.Tab("Box-prompt refinement"):
            state_clicks = gr.State([])
            state_pts = gr.State([])
            state_lbls = gr.State([])
            with gr.Row():
                with gr.Column(scale=1):
                    prompt_raw = gr.Image(type="numpy", label="Upload Image (click to add prompts)")
                    prompt_preview = gr.Image(type="numpy", label="Prompt Preview", interactive=False)
                    prompt_type = gr.Radio(
                        choices=["Box (2 clicks)", "Point"],
                        value="Box (2 clicks)",
                        label="Click Mode",
                    )
                    point_mode = gr.Radio(
                        choices=["Foreground (+)", "Background (-)"],
                        value="Foreground (+)",
                        label="Point Label",
                    )
                    box_input = gr.Textbox(
                        label="Box [x1,y1,x2,y2] (optional manual entry)",
                        placeholder="e.g. 50,40,400,450",
                    )
                    prompt_model = gr.Dropdown(
                        choices=["hq_sam", "sam"],
                        value="hq_sam",
                        label="Prompt Model",
                    )
                    hq_only = gr.Checkbox(value=True, label="HQ Token Only (single object)")
                    with gr.Row():
                        prompt_btn = gr.Button("Run Prompt Segmentation", variant="primary")
                        clear_btn = gr.Button("Clear Prompts")
                    prompt_info = gr.Textbox(label="Run Info", interactive=False)
                with gr.Column(scale=2):
                    with gr.Row():
                        prompt_mask = gr.Image(label="Mask", type="numpy")
                        prompt_cutout = gr.Image(label="Cutout (RGBA)", type="pil", image_mode="RGBA")
                        prompt_overlay = gr.Image(label="Overlay", type="numpy")

            prompt_raw.change(
                _clear_prompts,
                inputs=[prompt_raw],
                outputs=[prompt_preview, box_input, state_clicks, state_pts, state_lbls],
            )
            prompt_raw.select(
                _on_prompt_click,
                inputs=[prompt_raw, prompt_type, point_mode, box_input, state_clicks, state_pts, state_lbls],
                outputs=[prompt_preview, box_input, state_clicks, state_pts, state_lbls],
            )
            clear_btn.click(
                _clear_prompts,
                inputs=[prompt_raw],
                outputs=[prompt_preview, box_input, state_clicks, state_pts, state_lbls],
            )
            prompt_btn.click(
                _run_prompt,
                inputs=[prompt_raw, box_input, state_pts, state_lbls, prompt_model, hq_only],
                outputs=[prompt_mask, prompt_cutout, prompt_overlay, prompt_info],
            )

        with gr.Tab("Compare models"):
            with gr.Row():
                with gr.Column(scale=1):
                    cmp_in = gr.Image(type="numpy", label="Input Image")
                    cmp_box = gr.Textbox(
                        label="Optional Box [x1,y1,x2,y2] (auto-derived from BiRefNet if empty)",
                        placeholder="Leave blank for auto-box",
                    )
                    cmp_btn = gr.Button("Compare Plain SAM vs HQ-SAM vs BiRefNet", variant="primary")
                    cmp_info = gr.Textbox(label="Status", interactive=False)
                with gr.Column(scale=2):
                    cmp_out = gr.Image(label="Comparison Grid", type="numpy")
            cmp_btn.click(_run_compare, inputs=[cmp_in, cmp_box], outputs=[cmp_out, cmp_info])

        with gr.Tab("Text-prompt video"):
            with gr.Row():
                with gr.Column(scale=1):
                    tv_in = gr.Video(label="Input Video Clip (5-10s recommended)")
                    tv_prompt = gr.Textbox(
                        label="Free-Text Prompt",
                        placeholder="e.g. the red car and the person, segment the brown dog",
                        value="boy and bicycle",
                    )
                    tv_box_thresh = gr.Slider(0.10, 0.80, value=0.35, step=0.05, label="Box Threshold")
                    tv_text_thresh = gr.Slider(0.10, 0.80, value=0.25, step=0.05, label="Text Threshold")
                    tv_redetect = gr.Slider(5, 120, value=30, step=5, label="Re-detect Every (frames)")
                    tv_max_frames = gr.Slider(10, 600, value=150, step=10, label="Max Frames")
                    tv_max_res = gr.Slider(320, 1280, value=960, step=64, label="Max Longer Side (px)")
                    tv_stride = gr.Slider(1, 5, value=1, step=1, label="Frame Stride")
                    tv_refine = gr.Dropdown(
                        choices=["none", "hqsam", "birefnet"],
                        value="none",
                        label="Edge Refinement",
                    )
                    tv_btn = gr.Button("Run Text-Prompt Video Segmentation", variant="primary")
                    tv_parsed = gr.Textbox(label="Parsed Target Phrases", interactive=False)
                    tv_status = gr.Textbox(label="Run Status & Timings", interactive=False)
                with gr.Column(scale=2):
                    with gr.Row():
                        tv_overlay = gr.Video(label="Overlay Video (ID + Phrase)")
                        tv_cutout = gr.Video(label="Cutout Video")
                    tv_table = gr.Dataframe(
                        headers=["ID", "Phrase", "First Frame", "Last Frame", "Mean Confidence"],
                        label="Tracked Objects",
                        interactive=False,
                    )
                    tv_zip = gr.File(label="Download Masks (.zip)")
            tv_btn.click(
                _run_text_video,
                inputs=[
                    tv_in,
                    tv_prompt,
                    tv_box_thresh,
                    tv_text_thresh,
                    tv_redetect,
                    tv_max_frames,
                    tv_max_res,
                    tv_stride,
                    tv_refine,
                ],
                outputs=[tv_parsed, tv_status, tv_overlay, tv_cutout, tv_table, tv_zip],
            )
            _tv_examples = _load_text_video_examples()
            if _tv_examples:
                gr.Examples(
                    examples=_tv_examples,
                    inputs=[
                        tv_in,
                        tv_prompt,
                        tv_box_thresh,
                        tv_text_thresh,
                        tv_redetect,
                        tv_max_frames,
                        tv_max_res,
                        tv_stride,
                        tv_refine,
                    ],
                    label="Sample Clips & Prompts",
                )

        with gr.Tab("Video (no prompt, baseline)"):
            with gr.Row():
                with gr.Column(scale=1):
                    vid_in = gr.Video(label="Input Video Clip (5-10s recommended)")
                    vid_max_frames = gr.Number(value=150, precision=0, label="Max Frames (0 = all)")
                    vid_btn = gr.Button("Segment Video Frame-by-Frame (BiRefNet Baseline)", variant="primary")
                    vid_info = gr.Textbox(label="Video Stats", interactive=False)
                with gr.Column(scale=1):
                    vid_out = gr.Video(label="Cutout Video Output")
            vid_btn.click(_run_baseline_video, inputs=[vid_in, vid_max_frames], outputs=[vid_out, vid_info])

    return demo


def main() -> None:
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()
