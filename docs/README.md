# Unified Fine Image Segmentation

## Problem Statement
Fine-detail segmentation (hair, wires, fences, camouflaged objects, thin structures) is usually handled by separate task-specific models. This project studies whether one framework can produce accurate, sharp-edged masks across salient-object, camouflaged-object, thin-structure (dichotomous), and matting-style tasks, with optional prompt-based refinement.

## Architecture

```mermaid
flowchart TD
    IN["Input Image / Video Frame"] --> MODE{"Mode"}
    MODE -- "auto (BiRefNet_lite, FP16, 768x768)" --> BI["BiRefNet AutoModel (HF)"]
    MODE -- "box / point (HQ-SAM / SAM)" --> SAM["HQ-SAM (vit_tiny) / Plain SAM (vit_b)"]
    BOX["Optional Box / Point Prompts"] --> SAM
    BI --> MASK["Continuous Mask HxW [0,1]"]
    SAM --> MASK
    MASK --> FG["Fast Foreground Color Estimation (BiRefNet image_proc)"]
    FG --> OUT["Outputs: Mask PNG, RGBA Cutout, Overlay, Comparison Grid, MP4"]
```

## Supported Use Cases
1. **Product background removal:** Chains, jewelry, watch parts, fine product boundaries.
2. **Thin-structure objects:** Bicycle spokes, wire fences, fern leaves, cables.
3. **Camouflaged objects:** Blended wildlife (automatic BiRefNet + box-prompt fallback via HQ-SAM).
4. **Portrait / hair matting:** Fine flying hair strands and rimless glasses.
5. **Video segmentation:** Frame-by-frame cutout MP4 export with average FPS reporting.
6. **Interactive refinement:** Box or foreground/background point prompts via HQ-SAM or Plain SAM.

## Installation & Quickstart

```bash
git clone <repo-url> unified-fine-segmentation
cd unified-fine-segmentation
make setup
```

`setup.sh` clones the official third-party repositories (`BiRefNet`, `sam-hq`, `segment-anything`) into `third_party/`, creates `.venv/`, installs pinned dependencies from `requirements.txt`, and caches model checkpoints under `weights/`.

## Running CLI, Evaluation, Tests, and Demo

```bash
# 1. Run full pytest suite (writes docs/test_log.txt)
make test

# 2. Single-image CLI inference
.venv/bin/python -m src.cli --input data/samples/portrait/portrait_01.jpg --output outputs/cli_demo --mode auto
.venv/bin/python -m src.cli --input data/samples/product/product_00.jpg --output outputs/cli_demo --mode prompt --box 20,270,588,768

# 3. Video frame-by-frame segmentation
.venv/bin/python -m src.video --input data/samples/video/sample_clip.mp4 --output outputs/video/sample_clip_cutout.mp4

# 4. Run quantitative evaluation across data/eval/
make eval

# 5. Launch 4-tab Gradio Web UI (http://127.0.0.1:7860)
make demo
```

## Folder Map

```text
unified-fine-segmentation/
├── third_party/
│   ├── BiRefNet/            # Official BiRefNet repo (MIT)
│   ├── sam-hq/              # Official HQ-SAM repo (Apache 2.0)
│   └── segment-anything/    # Official Plain SAM repo (Apache 2.0)
├── src/
│   ├── config.py            # Hardware detection & <8GB VRAM runtime defaults
│   ├── pipeline.py          # Unified segment(), save_outputs(), comparison grids
│   ├── video.py             # Frame-by-frame MP4 segmentation
│   ├── evaluate.py          # Reuses BiRefNet S-measure, F-measure, MAE + IoU/Dice
│   ├── cli.py               # CLI entry point
│   └── app.py               # 4-tab Gradio demo (Auto | Box-prompt | Compare | Video)
├── data/
│   ├── samples/             # Freely licensed Wikimedia samples + SOURCES.md
│   └── eval/                # 48 labelled pairs across DIS5K, NC4K, P3M-10K, DUTS
├── outputs/                 # Masks, RGBA cutouts, overlays, comparison grids, MP4, CSVs
├── tests/                   # 10 pytest integration & unit tests
├── docs/                    # README.md, ATTRIBUTION.md, RESULTS.md, VERIFICATION.md, SLIDES.md
├── requirements.txt
├── setup.sh
└── Makefile
```
