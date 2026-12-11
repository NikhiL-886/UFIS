"""Benchmark & evaluation suite for text-prompted video segmentation (Grounding DINO + SAM 2.1)."""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

from .config import DATA_DIR, OUTPUTS_DIR, detect_hardware
from .pipeline import get_pipeline
from .text_video import run_text_video


DAVIS_PROMPTS: dict[str, str] = {
    "blackswan": "black swan",
    "bmx-trees": "person and bicycle",
    "camel": "camel",
    "car-roundabout": "car",
    "cows": "cow",
    "dog": "dog",
}


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float | None:
    a_bin = np.asarray(a, dtype=bool)
    b_bin = np.asarray(b, dtype=bool)
    union = float(np.logical_or(a_bin, b_bin).sum())
    if union <= 0.0:
        return None
    inter = float(np.logical_and(a_bin, b_bin).sum())
    return inter / union


def _boundary_f_measure(pred_mask: np.ndarray, gt_mask: np.ndarray, bound_th: float = 0.008) -> float:
    """Compute DAVIS boundary F-measure (Perazzi et al., CVPR 2016)."""
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)

    pred_any = bool(pred.any())
    gt_any = bool(gt.any())
    if not pred_any and not gt_any:
        return 1.0
    if pred_any != gt_any:
        return 0.0

    h, w = gt.shape[:2]
    diag = float(np.hypot(h, w))
    rad = max(1, int(round(bound_th * diag)))
    k3 = np.ones((3, 3), dtype=np.uint8)
    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))

    p_u8 = pred.astype(np.uint8)
    g_u8 = gt.astype(np.uint8)
    p_bound = cv2.dilate(p_u8, k3) ^ cv2.erode(p_u8, k3)
    g_bound = cv2.dilate(g_u8, k3) ^ cv2.erode(g_u8, k3)

    if not p_bound.any() or not g_bound.any():
        return 0.0

    p_dil = cv2.dilate(p_bound, k_tol) > 0
    g_dil = cv2.dilate(g_bound, k_tol) > 0

    prec = float(np.logical_and(p_bound > 0, g_dil).sum()) / float((p_bound > 0).sum())
    rec = float(np.logical_and(g_bound > 0, p_dil).sum()) / float((g_bound > 0).sum())
    if prec + rec <= 0.0:
        return 0.0
    return (2.0 * prec * rec) / (prec + rec)


def _load_run_masks(masks_dir: Path, num_frames: int, h: int, w: int) -> dict[int, dict[int, np.ndarray]]:
    """Load saved PNG masks per frame index and track ID."""
    per_frame: dict[int, dict[int, np.ndarray]] = {i: {} for i in range(num_frames)}
    if not masks_dir.is_dir():
        return per_frame
    for mp in sorted(masks_dir.glob("frame_*_id_*.png")):
        parts = mp.stem.split("_")
        # format: frame_00000_id_1
        try:
            f_idx = int(parts[1])
            oid = int(parts[3])
        except Exception:
            continue
        arr = np.array(Image.open(mp).convert("L"))
        if arr.shape[:2] != (h, w):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
        m = arr >= 128
        if m.any() and 0 <= f_idx < num_frames:
            per_frame[f_idx][oid] = m
    return per_frame


def _temporal_stability(
    per_frame: dict[int, dict[int, np.ndarray]],
    num_frames: int,
    h: int,
    w: int,
) -> dict[str, float]:
    """Compute per-track and union consecutive-frame IoU (higher = less flicker)."""
    # Union foreground mask per frame
    unions: list[np.ndarray] = []
    oids: set[int] = set()
    for f_idx in range(num_frames):
        u = np.zeros((h, w), dtype=bool)
        for oid, m in per_frame.get(f_idx, {}).items():
            oids.add(oid)
            u |= m
        unions.append(u)

    union_ious: list[float] = []
    for f_idx in range(max(0, num_frames - 1)):
        iou = _mask_iou(unions[f_idx], unions[f_idx + 1])
        if iou is not None:
            union_ious.append(iou)

    track_ious: list[float] = []
    for oid in sorted(oids):
        present = [f_idx for f_idx in range(num_frames) if oid in per_frame.get(f_idx, {})]
        if len(present) < 2:
            continue
        f_min, f_max = min(present), max(present)
        empty = np.zeros((h, w), dtype=bool)
        for f_idx in range(f_min, f_max):
            m1 = per_frame.get(f_idx, {}).get(oid, empty)
            m2 = per_frame.get(f_idx + 1, {}).get(oid, empty)
            iou = _mask_iou(m1, m2)
            if iou is not None:
                track_ious.append(iou)

    return {
        "union_ftf_iou": round(float(np.mean(union_ious)), 4) if union_ious else 0.0,
        "track_ftf_iou": round(float(np.mean(track_ious)), 4) if track_ious else 0.0,
    }


def make_contact_sheet(
    video_path: Path,
    out_png: Path,
    title: str,
    subtitle: str = "",
    num_tiles: int = 6,
) -> Path:
    """Create a 2x3 contact sheet PNG from evenly spaced frames of `video_path`."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for contact sheet: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    indices = np.linspace(0, max(0, total - 1), num_tiles, dtype=int).tolist()

    tiles: list[Image.Image] = []
    target_w = 320
    target_h = 200
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr_bgr = cap.read()
        if not ok:
            fr_rgb = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        else:
            fr_rgb = cv2.cvtColor(fr_bgr, cv2.COLOR_BGR2RGB)
            h0, w0 = fr_rgb.shape[:2]
            target_h = max(120, int(round(h0 * (target_w / max(w0, 1)))))
        pil_t = Image.fromarray(fr_rgb).resize((target_w, target_h), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(pil_t)
        draw.rectangle([(4, 4), (72, 24)], fill=(0, 0, 0))
        draw.text((8, 7), f"f={idx}", fill=(255, 255, 255))
        tiles.append(pil_t)
    cap.release()

    cols, rows = 3, 2
    pad = 8
    header_h = 48
    sheet_w = cols * target_w + (cols + 1) * pad
    sheet_h = header_h + rows * target_h + (rows + 1) * pad
    canvas = Image.new("RGB", (sheet_w, sheet_h), color=(24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((12, 8), title[:110], fill=(245, 245, 245), font=font)
    if subtitle:
        draw.text((12, 26), subtitle[:120], fill=(180, 210, 235), font=font)

    for i, tile in enumerate(tiles[: cols * rows]):
        r = i // cols
        c = i % cols
        x = pad + c * (target_w + pad)
        y = header_h + pad + r * (target_h + pad)
        canvas.paste(tile, (x, y))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def _offload_pipeline_models() -> None:
    pipe = get_pipeline()
    if getattr(pipe, "_birefnet", None) is not None:
        pipe._birefnet.to("cpu")
    if getattr(pipe, "_hqsam", None) is not None:
        pipe._hqsam.model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def eval_birefnet_baseline(clip_path: Path, max_frames: int | None = None) -> dict[str, Any]:
    """Measure frame-by-frame BiRefNet auto baseline temporal stability, FPS, and VRAM."""
    cap = cv2.VideoCapture(str(clip_path))
    frames: list[np.ndarray] = []
    while True:
        if max_frames is not None and len(frames) >= max_frames:
            break
        ok, fr_bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr_bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Empty clip: {clip_path}")

    pipe = get_pipeline()
    pipe.load_birefnet()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    masks: list[np.ndarray] = []
    t0 = time.perf_counter()
    for frm in frames:
        res = pipe.segment(Image.fromarray(frm), mode="auto", model_name="birefnet", refine_fg=False)
        masks.append(np.asarray(res["mask"]) >= 0.5)
    elapsed = time.perf_counter() - t0
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0
    _offload_pipeline_models()

    ious: list[float] = []
    for i in range(len(masks) - 1):
        iou = _mask_iou(masks[i], masks[i + 1])
        if iou is not None:
            ious.append(iou)

    return {
        "clip": clip_path.name,
        "num_frames": len(frames),
        "baseline_ftf_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "baseline_avg_fps": round(len(frames) / max(elapsed, 1e-6), 2),
        "baseline_peak_vram_gb": peak_vram,
        "elapsed_s": round(elapsed, 3),
    }


def eval_davis_sequences(out_root: Path) -> pd.DataFrame:
    """Evaluate zero-shot text-prompted tracking on local DAVIS 2017 val sequences."""
    davis_root = DATA_DIR / "eval_davis"
    if not (davis_root / "videos").is_dir():
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for seq, prompt in DAVIS_PROMPTS.items():
        vid_path = davis_root / "videos" / f"{seq}.mp4"
        gt_paths = sorted((davis_root / "Annotations" / "480p" / seq).glob("*.png"))
        if not vid_path.exists() or not gt_paths:
            continue

        run_dir = out_root / "davis_runs" / seq
        res = run_text_video(
            input_path=vid_path,
            prompt=prompt,
            output_dir=run_dir,
            box_threshold=0.35,
            text_threshold=0.25,
            redetect_every=30,
            refine="none",
        )
        orig_w, orig_h = res["orig_size"]
        num_frames = res["num_frames"]
        per_frame = _load_run_masks(Path(res["outputs"]["masks_dir"]), num_frames, orig_h, orig_w)
        stab = _temporal_stability(per_frame, num_frames, orig_h, orig_w)

        j_scores: list[float] = []
        f_scores: list[float] = []
        prev_best_oid: int | None = None
        id_switches = 0

        for f_idx in range(min(num_frames, len(gt_paths))):
            gt_arr = np.array(Image.open(gt_paths[f_idx]))
            gt_fg = gt_arr > 0
            pred_map = per_frame.get(f_idx, {})
            pred_union = np.zeros((orig_h, orig_w), dtype=bool)
            best_oid = None
            best_iou = 0.0
            for oid, m in pred_map.items():
                pred_union |= m
                iou_single = _mask_iou(m, gt_fg) or 0.0
                if iou_single > best_iou:
                    best_iou = iou_single
                    best_oid = oid

            if gt_fg.any() and best_oid is not None and best_iou >= 0.10:
                if prev_best_oid is not None and best_oid != prev_best_oid:
                    id_switches += 1
                prev_best_oid = best_oid

            j = _mask_iou(pred_union, gt_fg)
            j_scores.append(1.0 if (j is None and not gt_fg.any() and not pred_union.any()) else (j or 0.0))
            f_scores.append(_boundary_f_measure(pred_union, gt_fg))

        j_mean = float(np.mean(j_scores)) if j_scores else 0.0
        f_mean = float(np.mean(f_scores)) if f_scores else 0.0
        rows.append(
            {
                "sequence": seq,
                "prompt": prompt,
                "frames": num_frames,
                "J_iou": round(j_mean, 4),
                "F_boundary": round(f_mean, 4),
                "J_and_F": round(0.5 * (j_mean + f_mean), 4),
                "union_ftf_iou": stab["union_ftf_iou"],
                "num_tracks": len(res["tracks"]),
                "id_switches": id_switches,
                "avg_fps": res["avg_fps"],
                "peak_vram_gb": res["peak_vram_gb"],
            }
        )

    return pd.DataFrame(rows)


def run_evaluation(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_file = DATA_DIR / "samples" / "video_prompts.json"
    cfg_data = json.loads(prompts_file.read_text(encoding="utf-8"))

    sample_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []

    for clip_entry in cfg_data["clips"]:
        clip_path = Path(clip_entry["clip"])

        for p_idx, p_obj in enumerate(clip_entry["prompts"]):
            prompt = p_obj["prompt"]
            level = p_obj["level"]
            run_name = f"{clip_path.stem}_p{p_idx}_{level}"
            res = run_text_video(
                input_path=clip_path,
                prompt=prompt,
                output_dir=out_dir / "sample_runs" / run_name,
                box_threshold=0.35,
                text_threshold=0.25,
                redetect_every=30,
                refine="none",
            )
            orig_w, orig_h = res["orig_size"]
            per_frame = _load_run_masks(Path(res["outputs"]["masks_dir"]), res["num_frames"], orig_h, orig_w)
            stab = _temporal_stability(per_frame, res["num_frames"], orig_h, orig_w)

            make_contact_sheet(
                Path(res["outputs"]["overlay_mp4"]),
                out_dir / f"contact_{run_name}.png",
                title=f"{clip_path.name} | prompt: '{prompt}' ({level})",
                subtitle=f"tracks={len(res['tracks'])}, ftf_IoU={stab['track_ftf_iou']:.3f}, FPS={res['avg_fps']}",
            )

            sample_rows.append(
                {
                    "clip": clip_path.name,
                    "scenario": clip_entry["scenario"],
                    "level": level,
                    "prompt": prompt,
                    "frames": res["num_frames"],
                    "num_tracks": len(res["tracks"]),
                    "track_ftf_iou": stab["track_ftf_iou"],
                    "union_ftf_iou": stab["union_ftf_iou"],
                    "avg_fps": res["avg_fps"],
                    "peak_vram_gb": res["peak_vram_gb"],
                }
            )

    # DAVIS 2017 validation subset (clean VRAM before loading BiRefNet/HQ-SAM)
    davis_df = eval_davis_sequences(out_dir)

    # Failure cases (>= 3 documented failure modes with contact sheets)
    failure_specs = [
        (
            "failure_01_relational",
            DATA_DIR / "samples" / "video" / "horse_rider_clip.mp4",
            "the person left of the brown horse",
            0.35,
            0.25,
            "Relational spatial phrasing: Grounding DINO grounds nouns/phrases without spatial relation reasoning.",
        ),
        (
            "failure_02_absent_or_high_thresh",
            DATA_DIR / "samples" / "video" / "street_traffic_clip.mp4",
            "person",
            0.65,
            0.40,
            "Overly high box_threshold=0.65 drops mid-confidence or partially occluded pedestrians.",
        ),
        (
            "failure_03_lookalike_crowd",
            DATA_DIR / "samples" / "video" / "police_crowd_clip.mp4",
            "police officer",
            0.35,
            0.25,
            "Look-alike dense crowd + rapid motion causes overlapping tracks and ID churn.",
        ),
        (
            "failure_04_bmx_heavy_occlusion",
            DATA_DIR / "eval_davis" / "videos" / "bmx-trees.mp4",
            "person and bicycle",
            0.35,
            0.25,
            "Heavy tree-trunk occlusion splits thin bicycle parts or shifts ID when re-emerging.",
        ),
    ]
    failure_rows: list[dict[str, Any]] = []
    for fname, fclip, fprompt, bth, tth, fnote in failure_specs:
        if not fclip.exists():
            continue
        res = run_text_video(
            input_path=fclip,
            prompt=fprompt,
            output_dir=out_dir / "failure_runs" / fname,
            box_threshold=bth,
            text_threshold=tth,
            redetect_every=30,
            max_frames=80,
            refine="none",
        )
        sheet = make_contact_sheet(
            Path(res["outputs"]["overlay_mp4"]),
            out_dir / f"{fname}.png",
            title=f"{fname} | '{fprompt}' (box_th={bth})",
            subtitle=fnote,
        )
        failure_rows.append(
            {
                "case": fname,
                "clip": fclip.name,
                "prompt": fprompt,
                "status": res["status"],
                "num_tracks": len(res["tracks"]),
                "contact_sheet": str(sheet),
                "note": fnote,
            }
        )

    # Frame-by-frame BiRefNet baseline comparison on the 3 flagship clips
    base_by_clip: dict[str, dict[str, Any]] = {}
    for clip_entry in cfg_data["clips"]:
        clip_path = Path(clip_entry["clip"])
        base_stats = eval_birefnet_baseline(clip_path)
        baseline_rows.append(base_stats)
        base_by_clip[clip_path.name] = base_stats
    for row in sample_rows:
        bs = base_by_clip[row["clip"]]
        row["baseline_ftf_iou"] = bs["baseline_ftf_iou"]
        row["baseline_avg_fps"] = bs["baseline_avg_fps"]

    # Edge-refinement ablation on sample_clip.mp4 (first 60 frames)
    ablation_rows: list[dict[str, Any]] = []
    ab_clip = DATA_DIR / "samples" / "video" / "sample_clip.mp4"
    for ref_mode in ["none", "hqsam", "birefnet"]:
        res = run_text_video(
            input_path=ab_clip,
            prompt="boy and bicycle",
            output_dir=out_dir / "refine_ablation" / ref_mode,
            box_threshold=0.35,
            text_threshold=0.25,
            redetect_every=30,
            max_frames=60,
            refine=ref_mode,
        )
        _offload_pipeline_models()
        orig_w, orig_h = res["orig_size"]
        per_frame = _load_run_masks(Path(res["outputs"]["masks_dir"]), res["num_frames"], orig_h, orig_w)
        stab = _temporal_stability(per_frame, res["num_frames"], orig_h, orig_w)
        ablation_rows.append(
            {
                "refine": ref_mode,
                "frames": res["num_frames"],
                "num_tracks": len(res["tracks"]),
                "track_ftf_iou": stab["track_ftf_iou"],
                "refine_s": res["timings"]["refine_s"],
                "total_s": res["timings"]["total_s"],
                "avg_fps": res["avg_fps"],
                "peak_vram_gb": res["peak_vram_gb"],
            }
        )

    sample_df = pd.DataFrame(sample_rows)
    base_df = pd.DataFrame(baseline_rows)
    ab_df = pd.DataFrame(ablation_rows)
    fail_df = pd.DataFrame(failure_rows)

    sample_df.to_csv(out_dir / "sample_metrics.csv", index=False)
    base_df.to_csv(out_dir / "baseline_comparison.csv", index=False)
    ab_df.to_csv(out_dir / "refine_ablation.csv", index=False)
    fail_df.to_csv(out_dir / "failure_cases.csv", index=False)
    if not davis_df.empty:
        davis_df.to_csv(out_dir / "davis_metrics.csv", index=False)

    hw = detect_hardware()
    md_lines = [
        "# Text-Prompted Video Segmentation Evaluation Summary",
        "",
        f"Hardware: {hw.get('gpu_name') or 'CPU'} | VRAM: {hw.get('vram_total_gb')} GB | PyTorch: {torch.__version__}",
        "",
        "## Sample Clips (Grounding DINO + SAM 2.1 vs Frame-by-Frame BiRefNet Baseline)",
        "",
        sample_df.to_markdown(index=False),
        "",
        "## Frame-by-Frame BiRefNet Baseline (No Prompt)",
        "",
        base_df.to_markdown(index=False),
        "",
        "## Edge Refinement Ablation (`sample_clip.mp4`, first 60 frames)",
        "",
        ab_df.to_markdown(index=False),
        "",
    ]
    if not davis_df.empty:
        mean_j = davis_df["J_iou"].mean()
        mean_f = davis_df["F_boundary"].mean()
        mean_jf = davis_df["J_and_F"].mean()
        md_lines.extend(
            [
                "## DAVIS 2017 Validation Subset (Zero-Shot Text Prompts)",
                "",
                davis_df.to_markdown(index=False),
                "",
                f"Mean J={mean_j:.4f}, Mean F={mean_f:.4f}, Mean J&F={mean_jf:.4f}",
                "",
            ]
        )
    else:
        md_lines.extend(["## DAVIS 2017 Validation Subset", "", "Not available locally.", ""])

    md_lines.extend(["## Failure Cases", "", fail_df.to_markdown(index=False), ""])
    (out_dir / "video_eval_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote evaluation summary to {out_dir / 'video_eval_summary.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate text-prompted video segmentation")
    parser.add_argument(
        "--out-dir",
        default=str(OUTPUTS_DIR / "text_video_eval"),
        help="Directory for evaluation tables and contact sheets",
    )
    args = parser.parse_args()
    run_evaluation(Path(args.out_dir))


if __name__ == "__main__":
    main()
