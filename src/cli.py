"""Command-line interface for Unified Fine Image Segmentation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import save_outputs, segment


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


def main() -> None:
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
