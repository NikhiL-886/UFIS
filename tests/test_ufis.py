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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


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
    """10. Gradio app builds with the Text-prompt video and baseline tabs without exceptions."""
    import gradio as gr
    from src.app import build_app

    app = build_app()
    assert isinstance(app, gr.Blocks)
    cfg = app.get_config_file()
    tab_labels = [
        c.get("props", {}).get("label")
        for c in cfg.get("components", [])
        if c.get("type") == "tabitem"
    ]
    assert "Text-prompt video" in tab_labels
    assert "Video (no prompt, baseline)" in tab_labels


def test_prompt_parser():
    """11. prompt_parser extracts phrases, formats Grounding DINO text, and validates length."""
    from src.prompt_parser import format_for_grounding, parse

    phrases = parse("segment the red car and the person")
    assert phrases == ["red car", "person"]
    assert format_for_grounding(phrases) == "red car. person."

    with pytest.raises(ValueError, match="empty|Empty"):
        parse("   ")

    with pytest.raises(ValueError, match="too long|limit"):
        parse("car " * 300)


def test_grounding_cat():
    """12. Grounding DINO detects 'cat' inside bounds on portrait_00.jpg."""
    from src.grounding import detect

    img_path = PROJECT_ROOT / "data" / "samples" / "portrait" / "portrait_00.jpg"
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    boxes, scores, phrases = detect(im, ["cat"], box_threshold=0.35, text_threshold=0.25)

    assert len(boxes) >= 1
    assert len(boxes) == len(scores) == len(phrases)
    for x1, y1, x2, y2 in boxes:
        assert 0.0 <= x1 < x2 <= float(w)
        assert 0.0 <= y1 < y2 <= float(h)


def test_text_video_10_frames(tmp_path: Path):
    """13. Text-prompted video segmentation writes valid HxW masks for every frame."""
    from src.text_video import run_text_video

    clip = PROJECT_ROOT / "data" / "samples" / "video" / "sample_clip.mp4"
    out_dir = tmp_path / "tv_10f"
    res = run_text_video(
        input_path=clip,
        prompt="bicycle",
        output_dir=out_dir,
        max_frames=10,
        redetect_every=5,
    )
    assert res["status"] == "ok"
    assert res["num_frames"] == 10
    assert len(res["tracks"]) >= 1

    orig_w, orig_h = res["orig_size"]
    masks_dir = Path(res["outputs"]["masks_dir"])
    mask_files = sorted(masks_dir.glob("frame_*_id_*.png"))
    assert len(mask_files) >= 10

    non_empty = 0
    for f_idx in range(10):
        frame_masks = sorted(masks_dir.glob(f"frame_{f_idx:05d}_id_*.png"))
        assert len(frame_masks) >= 1, f"Expected mask at frame {f_idx}"
        for mf in frame_masks:
            arr = np.array(Image.open(mf).convert("L"))
            assert arr.shape == (orig_h, orig_w)
            assert set(np.unique(arr).tolist()).issubset({0, 255})
            if (arr > 0).any():
                non_empty += 1
    assert non_empty >= 1


def test_text_video_id_continuity(tmp_path: Path):
    """14. Single-object sample maintains a consistent object ID across re-detection intervals."""
    from src.text_video import run_text_video

    clip = PROJECT_ROOT / "data" / "samples" / "video" / "horse_rider_clip.mp4"
    out_dir = tmp_path / "tv_continuity"
    res = run_text_video(
        input_path=clip,
        prompt="horse",
        output_dir=out_dir,
        max_frames=30,
        redetect_every=15,
    )
    assert res["status"] == "ok"
    assert len(res["tracks"]) == 1
    tr = res["tracks"][0]
    assert tr["id"] == 1
    assert tr["first_frame"] == 0
    assert tr["last_frame"] >= 25
    assert tr["num_frames"] >= 25


def test_text_video_no_detection(tmp_path: Path):
    """15. Absent prompt returns graceful no_detections status without crashing."""
    from src.text_video import run_text_video

    clip = PROJECT_ROOT / "data" / "samples" / "video" / "sample_clip.mp4"
    out_dir = tmp_path / "tv_nodet"
    res = run_text_video(
        input_path=clip,
        prompt="giraffe",
        output_dir=out_dir,
        max_frames=10,
        redetect_every=5,
    )
    assert res["status"] == "no_detections"
    assert "No objects matched" in res["message"]
    assert res["tracks"] == []
    assert Path(res["outputs"]["overlay_mp4"]).exists()


def test_cli_video_text_and_ffprobe(tmp_path: Path):
    """16. CLI video-text runs end-to-end and writes a playable 10-frame overlay.mp4 + result.json."""
    clip = PROJECT_ROOT / "data" / "samples" / "video" / "horse_rider_clip.mp4"
    out_dir = tmp_path / "cli_tv"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.cli",
            "video-text",
            "--input",
            str(clip),
            "--prompt",
            "horse",
            "--max-frames",
            "10",
            "--redetect-every",
            "10",
            "--refine",
            "none",
            "--output",
            str(out_dir),
        ],
        check=True,
    )
    overlay = out_dir / "overlay.mp4"
    result_json = out_dir / "result.json"
    assert overlay.exists() and overlay.stat().st_size > 0
    assert result_json.exists() and result_json.stat().st_size > 0

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,nb_frames",
            "-of",
            "default=noprint_wrappers=1",
            str(overlay),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "nb_frames=10" in probe.stdout
