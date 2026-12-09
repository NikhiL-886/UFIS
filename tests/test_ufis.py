"""End-to-end test suite for Unified Fine Image Segmentation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image
import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _find_sample_image(tmp_path: Path) -> Path:
    """Return a real sample image if available, else create a clear foreground test image."""
    samples_dir = PROJECT_ROOT / "data" / "samples"
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        found = sorted(samples_dir.rglob(ext))
        if found:
            return found[0]

    # Clear dark-background + bright-object fallback if tests run before sample download.
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    cv2.circle(img, (128, 128), 64, (230, 210, 190), -1)
    p = tmp_path / "synthetic_fg.png"
    Image.fromarray(img).save(p)
    return p


def test_imports():
    """1. All project modules import cleanly without error."""
    import src.app  # noqa: F401
    import src.cli  # noqa: F401
    import src.config  # noqa: F401
    import src.evaluate  # noqa: F401
    import src.pipeline  # noqa: F401
    import src.video  # noqa: F401


def test_model_load():
    """2. BiRefNet and HQ-SAM load and report device + load time."""
    from src.pipeline import get_pipeline

    pipe = get_pipeline()
    biref = pipe.load_birefnet()
    hq = pipe.load_hq_sam()
    assert biref is not None
    assert hq is not None
    assert "birefnet" in pipe.load_times
    assert "hq_sam" in pipe.load_times
    print(f"Device={pipe.config.device}, load_times={pipe.load_times}")


def test_inference_shape(tmp_path: Path):
    """3. Output mask matches input HxW, float dtype, values in [0, 1]."""
    from src.pipeline import segment

    img_path = _find_sample_image(tmp_path)
    with Image.open(img_path) as im:
        w, h = im.size

    res = segment(img_path, mode="auto", refine_fg=False)
    mask = res["mask"]
    assert mask.shape == (h, w)
    assert np.issubdtype(mask.dtype, np.floating)
    assert float(mask.min()) >= 0.0
    assert float(mask.max()) <= 1.0


def test_not_degenerate(tmp_path: Path):
    """4. On a clear foreground sample, mask is neither all-0 nor all-1."""
    from src.pipeline import segment

    img_path = _find_sample_image(tmp_path)
    res = segment(img_path, mode="auto", refine_fg=False)
    fg_ratio = float(res["binary_mask"].mean())
    assert 0.01 < fg_ratio < 0.99, f"Degenerate mask fg_ratio={fg_ratio}"


def test_cutout(tmp_path: Path):
    """5. RGBA cutout alpha matches mask; saved PNG reopens identically."""
    from src.pipeline import save_outputs, segment

    img_path = _find_sample_image(tmp_path)
    res = segment(img_path, mode="auto", refine_fg=False)
    expected_alpha = np.round(np.clip(res["mask"], 0.0, 1.0) * 255.0).astype(np.uint8)
    rgba = res["cutout_rgba"]
    assert rgba.ndim == 3 and rgba.shape[2] == 4
    assert np.array_equal(rgba[:, :, 3], expected_alpha)

    saved = save_outputs(res, tmp_path / "out", stem="sample")
    with Image.open(saved["cutout"]) as reopened:
        assert reopened.mode == "RGBA"
        reopened_arr = np.array(reopened)
        assert reopened_arr.shape == rgba.shape
        assert np.array_equal(reopened_arr[:, :, 3], expected_alpha)


def test_box_prompt(tmp_path: Path):
    """6. Box prompt mask overlaps the requested box region (IoU > 0.25)."""
    from src.pipeline import segment

    img = np.zeros((256, 256, 3), dtype=np.uint8)
    box = [64, 64, 192, 192]
    cv2.rectangle(img, (72, 72), (184, 184), (240, 220, 200), -1)
    p = tmp_path / "box_fg.png"
    Image.fromarray(img).save(p)

    res = segment(p, mode="box", box=box, refine_fg=False)
    box_mask = np.zeros((256, 256), dtype=bool)
    box_mask[box[1] : box[3], box[0] : box[2]] = True

    pred_mask = res["binary_mask"]
    inter = np.logical_and(pred_mask, box_mask).sum()
    union = np.logical_or(pred_mask, box_mask).sum()
    iou = float(inter / union) if union > 0 else 0.0
    assert iou > 0.25, f"Box IoU too low: {iou:.3f}"


def test_cli(tmp_path: Path):
    """7. CLI runs on one image and writes mask, cutout, and overlay files."""
    img_path = _find_sample_image(tmp_path)
    out_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.cli",
            "--input",
            str(img_path),
            "--output",
            str(out_dir),
            "--mode",
            "auto",
            "--no-refine",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "outputs" in proc.stdout
    assert (out_dir / f"{img_path.stem}_mask.png").exists()
    assert (out_dir / f"{img_path.stem}_cutout.png").exists()
    assert (out_dir / f"{img_path.stem}_overlay.png").exists()


def test_video(tmp_path: Path):
    """8. 10-frame clip produces a playable output MP4."""
    from src.video import process_video

    in_vid = tmp_path / "clip10.mp4"
    out_vid = tmp_path / "clip10_out.mp4"
    with imageio.get_writer(str(in_vid), fps=10.0, codec="libx264") as writer:
        for i in range(10):
            frame = np.zeros((192, 192, 3), dtype=np.uint8)
            cv2.circle(frame, (70 + i * 5, 96), 40, (240, 200, 180), -1)
            writer.append_data(frame)

    stats = process_video(in_vid, out_vid, max_frames=10)
    assert out_vid.exists() and out_vid.stat().st_size > 0
    assert stats["num_frames"] == 10

    cap = cv2.VideoCapture(str(out_vid))
    assert cap.isOpened()
    read_frames = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        read_frames += 1
    cap.release()
    assert read_frames == 10


def test_eval_metrics():
    """9. Eval metrics return 1.0 for identical masks and low values for inverted masks."""
    from src.evaluate import compute_pair_metrics

    gt = np.zeros((128, 128), dtype=np.uint8)
    gt[32:96, 32:96] = 255
    inv = 255 - gt

    same = compute_pair_metrics(gt, gt)
    assert same["s_measure"] == pytest.approx(1.0, abs=1e-4)
    assert same["max_fm"] == pytest.approx(1.0, abs=1e-4)
    assert same["iou"] == pytest.approx(1.0, abs=1e-4)
    assert same["dice"] == pytest.approx(1.0, abs=1e-4)
    assert same["mae"] == pytest.approx(0.0, abs=1e-4)

    diff = compute_pair_metrics(inv, gt)
    assert diff["s_measure"] < 0.35
    assert diff["adp_fm"] == pytest.approx(0.0, abs=1e-4)
    assert diff["iou"] == pytest.approx(0.0, abs=1e-4)
    assert diff["dice"] == pytest.approx(0.0, abs=1e-4)
    assert diff["mae"] == pytest.approx(1.0, abs=1e-4)


def test_app_smoke():
    """10. Gradio app builds without exceptions."""
    import gradio as gr
    from src.app import build_app

    app = build_app()
    assert isinstance(app, gr.Blocks)
