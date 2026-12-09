"""Evaluation script reusing BiRefNet's official S-measure, F-measure, and MAE metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from .config import BIREFNET_DIR, EVAL_DIR, OUTPUTS_DIR
from .pipeline import get_pipeline

if str(BIREFNET_DIR) not in sys.path:
    sys.path.insert(0, str(BIREFNET_DIR))

from evaluation.metrics import FMeasure, MAEMeasure, SMeasure  # noqa: E402


def _to_uint8_pair(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert float [0,1] or uint8 [0,255] masks to uint8 [0,255] and float [0,1]."""
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    if p.max() > 1.0:
        p = p / 255.0
    if g.max() > 1.0:
        g = g / 255.0
    p = np.clip(p, 0.0, 1.0)
    g = np.clip(g, 0.0, 1.0)
    p_u8 = np.round(p * 255.0).astype(np.uint8)
    g_u8 = (g > 0.5).astype(np.uint8) * 255
    return p_u8, g_u8, p, (g > 0.5)


def compute_pair_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    """Compute S-measure, max F-measure, adaptive F-measure, MAE, IoU, and Dice."""
    p_u8, g_u8, p_f, g_bin = _to_uint8_pair(pred_mask, gt_mask)

    sm = SMeasure()
    fm = FMeasure()
    mae = MAEMeasure()

    sm.step(pred=p_u8, gt=g_u8)
    fm.step(pred=p_u8, gt=g_u8)
    mae.step(pred=p_u8, gt=g_u8)

    p_bin = p_f >= 0.5
    inter = float(np.logical_and(p_bin, g_bin).sum())
    union = float(np.logical_or(p_bin, g_bin).sum())
    denom_dice = float(p_bin.sum() + g_bin.sum())

    iou = inter / union if union > 0 else (1.0 if inter == 0 else 0.0)
    dice = (2.0 * inter) / denom_dice if denom_dice > 0 else (1.0 if inter == 0 else 0.0)

    fm_res = fm.get_results()["fm"]
    return {
        "s_measure": float(sm.get_results()["sm"]),
        "max_fm": float(np.max(fm_res["curve"])),
        "adp_fm": float(fm_res["adp"]),
        "mae": float(mae.get_results()["mae"]),
        "iou": float(iou),
        "dice": float(dice),
    }


def box_from_gt_mask(gt_mask: np.ndarray, pad: int = 4) -> list[int]:
    """Derive tight XYXY bounding box from a binary/grayscale GT mask."""
    h, w = gt_mask.shape[:2]
    fg = gt_mask > (128 if gt_mask.max() > 1.0 else 0.5)
    ys, xs = np.where(fg)
    if len(xs) == 0 or len(ys) == 0:
        return [0, 0, w - 1, h - 1]
    return [
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(w - 1, int(xs.max()) + pad),
        min(h - 1, int(ys.max()) + pad),
    ]


def _discover_pairs(eval_root: Path) -> list[tuple[str, Path, Path]]:
    """Find (category, image_path, gt_path) pairs under eval_root."""
    pairs: list[tuple[str, Path, Path]] = []
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def _collect(cat: str, im_dir: Path, gt_dir: Path) -> None:
        if not im_dir.is_dir() or not gt_dir.is_dir():
            return
        gt_by_stem = {p.stem: p for p in sorted(gt_dir.iterdir()) if p.suffix.lower() in exts}
        for im_p in sorted(im_dir.iterdir()):
            if im_p.suffix.lower() not in exts:
                continue
            gt_p = gt_by_stem.get(im_p.stem)
            if gt_p is not None:
                pairs.append((cat, im_p, gt_p))

    if (eval_root / "im").is_dir() and (eval_root / "gt").is_dir():
        _collect("all", eval_root / "im", eval_root / "gt")
    else:
        for sub in sorted(eval_root.iterdir()):
            if sub.is_dir():
                _collect(sub.name, sub / "im", sub / "gt")
    return pairs


def evaluate_dataset(
    eval_root: str | Path = EVAL_DIR,
    models: tuple[str, ...] = ("birefnet", "sam", "hq_sam"),
    out_dir: str | Path = OUTPUTS_DIR,
    limit: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Evaluate models across labelled image/GT mask pairs.

    Protocol: BiRefNet runs fully automatically (`mode='auto'`). Plain SAM and HQ-SAM
    receive a bounding-box prompt tightly derived from the ground-truth mask (+4px pad).
    """
    eval_path = Path(eval_root)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    pairs = _discover_pairs(eval_path)
    if limit is not None:
        pairs = pairs[:limit]
    if not pairs:
        raise FileNotFoundError(
            f"No image/gt pairs found under {eval_path}. Expected `<cat>/im/*` & `<cat>/gt/*` or `im/*` & `gt/*`."
        )

    pipe = get_pipeline()
    rows: list[dict[str, Any]] = []

    # Run one model at a time across the dataset to keep VRAM footprint minimal.
    for model_name in models:
        for cat, im_p, gt_p in pairs:
            gt_arr = np.array(Image.open(gt_p).convert("L"))
            if model_name == "birefnet":
                res = pipe.segment(im_p, mode="auto", model_name="birefnet", refine_fg=False)
            else:
                gt_box = box_from_gt_mask(gt_arr, pad=4)
                res = pipe.segment(im_p, mode="box", box=gt_box, model_name=model_name, refine_fg=False)

            m = compute_pair_metrics(res["mask"], gt_arr)
            rows.append(
                {
                    "category": cat,
                    "image": im_p.name,
                    "model": model_name,
                    "s_measure": m["s_measure"],
                    "max_fm": m["max_fm"],
                    "adp_fm": m["adp_fm"],
                    "mae": m["mae"],
                    "iou": m["iou"],
                    "dice": m["dice"],
                    "time_s": res["meta"]["inference_time_s"],
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_path / "eval_per_image.csv", index=False)

    metric_cols = ["s_measure", "max_fm", "mae", "iou", "dice", "time_s"]
    summary_cat = (
        df.groupby(["category", "model"], as_index=False)[metric_cols]
        .mean()
        .round(4)
    )
    summary_overall = (
        df.groupby(["model"], as_index=False)[metric_cols]
        .mean()
        .round(4)
    )
    summary_overall.insert(0, "category", "OVERALL")
    summary = pd.concat([summary_cat, summary_overall], ignore_index=True)

    summary.to_csv(out_path / "eval_summary.csv", index=False)
    md_table = summary.to_markdown(index=False)
    (out_path / "eval_summary.md").write_text(md_table + "\n", encoding="utf-8")
    return df, summary, md_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BiRefNet, plain SAM, and HQ-SAM")
    parser.add_argument("--eval-dir", type=str, default=str(EVAL_DIR))
    parser.add_argument("--out-dir", type=str, default=str(OUTPUTS_DIR))
    parser.add_argument("--models", nargs="+", default=["birefnet", "sam", "hq_sam"])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    _, _, md_table = evaluate_dataset(
        eval_root=args.eval_dir,
        models=tuple(args.models),
        out_dir=args.out_dir,
        limit=args.limit,
    )
    print(md_table)


if __name__ == "__main__":
    main()
