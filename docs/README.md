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
│   ├── cli.py               # CLI entry point (segment, eval, video, video-text)
│   ├── prompt_parser.py     # Rule-based (+ optional env LLM) prompt parser
│   ├── grounding.py         # Grounding DINO text-to-box detector
│   ├── text_video.py        # Grounding DINO + SAM 2.1 tracked video pipeline
│   ├── evaluate_video.py    # Video J&F, temporal stability, FPS & failure benchmark
│   └── app.py               # 5-tab Gradio demo (Auto | Box | Compare | Text Video | Baseline)
├── data/
│   ├── samples/             # Freely licensed Wikimedia samples + SOURCES.md + video_prompts.json
│   ├── eval/                # 48 labelled image pairs across DIS5K, NC4K, P3M-10K, DUTS
│   └── eval_davis/          # 6 labelled DAVIS 2017 val video sequences (480p)
├── outputs/                 # Masks, RGBA cutouts, overlays, comparison grids, MP4, CSVs
├── tests/                   # 16 pytest integration & unit tests
├── docs/                    # README.md, ATTRIBUTION.md, RESULTS.md, VERIFICATION.md, SLIDES.md
├── requirements.txt
├── setup.sh
└── Makefile
```

---

## Text-prompted video segmentation

> **Models are by the original authors; this project integrates and evaluates them.**

UFIS supports open-vocabulary text-prompted object tracking and segmentation in video by combining **Grounding DINO** (`IDEA-Research/grounding-dino-tiny`) for periodic keyframe phrase grounding and **SAM 2.1** (`sam2.1_hiera_tiny`) for forward/backward temporal mask propagation and continuous object ID tracking (following `Grounded-SAM-2`). The original BiRefNet frame-by-frame video pipeline remains available as the **Video (no prompt, baseline)** tab.

```mermaid
flowchart LR
    P["User Text Prompt"] --> PP["prompt_parser.py\n(clean phrases -> 'a. b.')"]
    V["Input Video"] --> EX["JPEG Frames (<=960px)\n+ Chunks (overlap=4)"]
    EX --> GD["grounding.py\n(Grounding DINO every N frames)"]
    PP --> GD
    GD --> MATCH["Box/Mask IoU Continuous-ID\n+ NMS Deduplication"]
    MATCH --> SAM2["SAM 2.1 VideoPredictor\n(Backward + Forward Propagation)"]
    SAM2 --> REF["Optional Refine\n(none | hqsam | birefnet)"]
    REF --> OUT["overlay.mp4, cutout.mp4,\nmasks/*.png, masks.zip, result.json"]
```

### Install & Setup

```bash
make setup
```

### CLI Usage

```bash
# Quick 2-minute text-prompted video demo
python -m src.cli video-text \
  --input data/samples/video/horse_rider_clip.mp4 \
  --prompt "the brown horse and the person" \
  --box-threshold 0.35 \
  --text-threshold 0.25 \
  --redetect-every 30 \
  --refine none \
  --output outputs/text_video/horse_demo

# Built-in Makefile demo & full video benchmark
make demo-text-video
make eval-text-video
```

### Gradio App Usage

```bash
python -m src.app
```

Open `http://127.0.0.1:7860/` and select the **Text-prompt video** tab:
1. Upload a clip (or click a row in the built-in examples table).
2. Type a prompt (e.g., `"boy and bicycle"`), inspect **Parsed Target Phrases**, adjust thresholds / re-detect interval / resolution / `--refine`, and click **Run Text-Prompted Video**.
3. Inspect the **Segmented Overlay Video**, **Tracked Objects Table** (`id, phrase, first_frame, last_frame, num_frames, mean_confidence`), and download **Masks Archive (ZIP)**.
4. Use the **Video (no prompt, baseline)** tab to compare against the original frame-by-frame BiRefNet cutout pipeline.

### Example Prompts: What Works Well vs. What Fails

| Prompt Type | Examples | Expected Behaviour |
|---|---|---|
| Clear nouns & simple color/class attributes | `"horse"`, `"the brown horse"`, `"boy, bicycle, and helmet"` | Grounding DINO detects crisp boxes and SAM 2.1 keeps consistent IDs across frames. |
| Newly entering objects | `"person and bicycle"` on `street_traffic_clip.mp4` | Periodic keyframe re-detection (`--redetect-every 30`) discovers objects entering later and back-propagates masks. |
| Spatial / relational or ordinal prompts | `"the person left of the brown horse"`, `"the second person"` | **Fails or over-detects:** phrase grounding ignores left/right/ordinal relations. |
| High thresholds on crowded/occluded scenes | `"person"` with `box_threshold=0.65` | Drops partially occluded or low-contrast people cleanly, leaving incomplete coverage. |

### Limitations (`LIMITATIONS`)

- **Phrase grounding vs. language reasoning:** Grounding DINO performs phrase grounding rather than full relational or counting reasoning; prompts such as `"the dog left of the car"` or `"the second person"` can ground every matching object or fail.
- **Occlusion & look-alike confusion:** Targets undergoing long or heavy occlusion (`bmx-trees`) or crowded scenes with similar appearances (`police_crowd_clip.mp4`) can drop tracks or experience ID switches/merges.
- **Threshold sensitivity:** Recall and precision depend heavily on `box_threshold` and `text_threshold` (too low introduces false positives; too high drops partially visible objects).
- **GPU memory & resolution constraints:** Runs on 6 GB VRAM via `sam2.1_hiera_tiny`, `bfloat16` autocast, `offload_video_to_cpu=True`, `offload_state_to_cpu=True`, 960 px max side, and chunked windows (`chunk_size=120`); longer or higher-resolution clips require `--stride`, `--max-resolution`, or `--max-frames`.
- **Temporal mask imperfections:** Masks are generated zero-shot and are not guaranteed to be temporally perfect across extreme blur, rapid appearance changes, or thin fragmented parts.
