"""Command-line interface for Unified Fine Image & Text-Prompted Video Segmentation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import save_outputs, segment
from .text_video import run_text_video


def _parse_box(box_str: str | None) -> list[float] | None:
    if not box_str:
        return None
    parts = [float(x.strip()) for x in box_str.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 comma-separated coordinates for --box, got: {box_str}")
    return parts


def _parse_points(pts_str: str | None) -> list[list[float]] | None:
    if not pts_str:
        return None
    pts = []
    for pair in pts_str.split(";"):
        pair = pair.strip()
        if not pair:
            continue
        x_str, y_str = pair.split(",")
        pts.append([float(x_str.strip()), float(y_str.strip())])
    return pts or None


def _parse_labels(lbl_str: str | None) -> list[int] | None:
    if not lbl_str:
        return None
    return [int(x.strip()) for x in lbl_str.split(",") if x.strip()]


def _video_text_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli video-text",
        description="Text-prompted video segmentation (Grounding DINO + SAM 2.1 tracking)",
    )
    parser.add_argument("--input", required=True, help="Input video file path")
    parser.add_argument("--prompt", required=True, help="Natural-language object prompt")
    parser.add_argument("--output", default=None, help="Output directory (default: outputs/text_video/<run_id>)")
    parser.add_argument("--box-threshold", type=float, default=0.35, help="Grounding DINO box confidence threshold")
    parser.add_argument("--text-threshold", type=float, default=0.25, help="Grounding DINO text similarity threshold")
    parser.add_argument("--redetect-every", type=int, default=30, help="Keyframe re-detection interval")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max extracted frames")
    parser.add_argument("--max-res", type=int, default=960, help="Max longer side for SAM 2 processing")
    parser.add_argument("--stride", type=int, default=1, help="Frame sampling stride")
    parser.add_argument(
        "--refine",
        choices=["none", "hqsam", "birefnet"],
        default="none",
        help="Optional per-frame crop edge refinement",
    )
    parser.add_argument(
        "--parser",
        choices=["rules", "llm"],
        default="rules",
        help="Prompt parser backend (default: offline rules)",
    )
    args = parser.parse_args(argv)

    result = run_text_video(
        input_path=args.input,
        prompt=args.prompt,
        output_dir=args.output,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        redetect_every=args.redetect_every,
        max_frames=args.max_frames,
        max_resolution=args.max_res,
        stride=args.stride,
        refine=args.refine,
        parser=args.parser,
    )
    print(json.dumps(result, indent=2))


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "video-text":
        _video_text_main(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(description="Unified Fine Image Segmentation CLI")
    parser.add_argument("--input", required=True, help="Input image path")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument(
        "--mode",
        choices=["auto", "prompt", "box", "point"],
        default="auto",
        help="Segmentation mode",
    )
    parser.add_argument(
        "--model",
        choices=["birefnet", "birefnet_lite", "birefnet_general", "hq_sam", "sam"],
        default=None,
        help="Optional explicit model backend",
    )
    parser.add_argument("--box", default=None, help="Box prompt as x1,y1,x2,y2")
    parser.add_argument("--points", default=None, help="Point prompts as 'x1,y1;x2,y2'")
    parser.add_argument("--point-labels", default=None, help="Comma-separated point labels (1=fg, 0=bg)")
    parser.add_argument("--no-refine", action="store_true", help="Disable foreground color refinement")
    args = parser.parse_args()

    in_path = Path(args.input)
    res = segment(
        image_path=in_path,
        mode=args.mode,
        box=_parse_box(args.box),
        points=_parse_points(args.points),
        point_labels=_parse_labels(args.point_labels),
        model_name=args.model,
        refine_fg=not args.no_refine,
    )
    saved = save_outputs(res, args.output, stem=in_path.stem)
    print(
        json.dumps(
            {
                "meta": res["meta"],
                "outputs": {k: str(v) for k, v in saved.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
