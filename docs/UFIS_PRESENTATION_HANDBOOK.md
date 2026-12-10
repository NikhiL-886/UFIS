# UFIS – COMPLETE PROJECT UNDERSTANDING & PRESENTATION HANDBOOK

**Project Title:** UFIS – Unified Fine Image Segmentation  
**Repository Root:** `/home/mikasa/Projects/UFIS/unified-fine-segmentation`  
**Primary Interface:** 4-Tab Gradio Web App (`http://127.0.0.1:7860`) + Python CLI + Evaluation & Video Pipelines  

---

## Table of Contents
1. [Quick-Start Briefing (Read This First — 2-Minute Truth & Scope Check)](#quick-start-briefing-read-this-first)
2. [Phase 1: Complete Project Investigation](#phase-1-complete-project-investigation)
3. [Phase 2: Learn the Project From Zero](#phase-2-learn-the-project-from-zero)
4. [Phase 3: Complete Code Walkthrough & Execution Trace](#phase-3-complete-code-walkthrough--execution-trace)
5. [Phase 4: How to Run and Demonstrate the Project](#phase-4-how-to-run-and-demonstrate-the-project)
6. [Phase 5: Word-for-Word Presentation Script (10–15 Minutes)](#phase-5-word-for-word-presentation-script-1015-minutes)
7. [Phase 6: Step-by-Step Live Demonstration Script](#phase-6-step-by-step-live-demonstration-script)
8. [Phase 7: How to Explain and Defend Results](#phase-7-how-to-explain-and-defend-results)
9. [Phase 8: Professor's Viva Questions (40 Questions Across 8 Categories)](#phase-8-professors-viva-questions-40-questions-across-8-categories)
10. [Phase 9: Last-Minute Revision Sheet](#phase-9-last-minute-revision-sheet)

---

## Quick-Start Briefing (Read This First)

If you have very little time before meeting your professor, memorize these **five core truths** about what is actually built in your codebase:

1. **What UFIS actually is:** UFIS is a **unified integration, inference, visualization, and evaluation framework** written in Python (`src/`) that combines **BiRefNet** (`BiRefNet_lite`), **HQ-SAM** (`Light HQ-SAM`, `vit_tiny`), and **Plain SAM** (`vit_b`, used as the comparison baseline) into one working application (Gradio Web UI + CLI + Video processor + Quantitative Evaluator).
2. **Did we train a new model from scratch?** **No.** The project uses **pretrained weights** published by the original authors of BiRefNet, HQ-SAM, and Meta's Segment Anything (SAM). Your engineering contribution is the **unified pipeline, hardware-aware low-VRAM runtime (`< 6 GB` GPU), interactive Gradio demo, CLI, frame-by-frame video pipeline, and 48-image quantitative benchmark**.
3. **How BiRefNet and HQ-SAM work together in code:** They operate as **two complementary branches** inside `src/pipeline.py`, not an automatic two-stage cascade:
   - **Automatic Mode (`mode="auto"`):** Uses **BiRefNet** (`ZhengPeng7/BiRefNet_lite`) to segment fine details (hair, jewelry, thin structures, portraits) with zero user clicks, followed by optional `refine_foreground` color estimation.
   - **Prompt Mode (`mode="prompt"` / `"box"` / `"point"`):** Uses **HQ-SAM** (or Plain SAM for comparison) when the user clicks a bounding box or foreground/background points to isolate a specific object or recover camouflaged targets.
   - *(In the "Compare models" tab / `create_comparison_grid()`, if the user leaves the box blank, BiRefNet's mask is used to auto-compute a bounding box `_auto_foreground_box()` solely so Plain SAM and HQ-SAM can be benchmarked fairly on the same object.)*
4. **What datasets & domains are ACTUALLY implemented vs. conceptual future scope:**
   - **Actually implemented & tested:** Product background removal (`DUTS` / product jewelry & watch samples), thin-structure dichotomous segmentation (`DIS5K` / fern, fence, bridge), camouflaged wildlife (`NC4K` / gecko, moth, owl), portrait/hair matting (`P3M-10K` / windblown hair, glasses), and short MP4 video clips (`sample_clip.mp4`).
   - **Conceptual / Future application domains (NOT implemented in code):** Solar filament segmentation, cell/mitochondria microscopy segmentation, and railway CCTV suspicious-object surveillance. Mention these strictly as **motivated target domains / future extensions**, never as already-tested datasets in this repo.
5. **Your strongest real benchmark finding:** Across 48 labelled test images, automatic `BiRefNet_lite` wins on fine-detail automatic tasks (`0.9911` IoU on portraits, `0.8000` IoU on thin DIS5K structures), **HQ-SAM** (`vit_tiny`) beats **Plain SAM** (`vit_b`) by `+16.9%` IoU on portraits while running **4.3x faster** (`0.1115s` vs `0.4752s`), and on camouflaged scenes (`NC4K`) where unprompted BiRefNet drops to `0.4112` IoU, spatial box prompts let HQ-SAM/SAM recover the hidden object (`0.6118`–`0.6474` IoU).

---

## Phase 1: Complete Project Investigation

### 1.1 Complete Folder Structure (Verified on Disk)
```text
unified-fine-segmentation/
├── Makefile                        # Shortcuts: make setup, make test, make demo, make eval, make all
├── requirements.txt                # 108 pinned Python packages (PyTorch 2.15.0+cu132, Gradio 6.33.0, etc.)
├── setup.sh                        # Clones third_party/, creates .venv, installs deps, downloads weights
├── src/                            # YOUR CORE APPLICATION CODE
│   ├── __init__.py                 # Exports SegmentationPipeline, get_pipeline, save_outputs, segment
│   ├── config.py                   # Paths, hardware/VRAM detection, RuntimeConfig.auto()
│   ├── pipeline.py                 # Model loading, GPU offloading, BiRefNet & SAM/HQ-SAM inference, cutouts, grids
│   ├── app.py                      # 4-tab Gradio Web UI (http://127.0.0.1:7860)
│   ├── cli.py                      # Command-line single-image segmentation tool
│   ├── video.py                    # Frame-by-frame MP4 video cutout pipeline (BiRefNet)
│   └── evaluate.py                 # 48-image quantitative benchmark (S-measure, F-measure, MAE, IoU, Dice)
├── tests/
│   └── test_ufis.py                # 10 automated pytest integration & unit tests
├── third_party/                    # Upstream author repos used at runtime (unmodified)
│   ├── BiRefNet/                   # Used for refine_foreground() and official evaluation metrics
│   ├── sam-hq/                     # Installed editable (`pip install -e`), provides SamPredictor & MaskDecoderHQ
│   └── segment-anything/           # Upstream Plain SAM reference clone
├── Concurrent_Pipeline/            # Standalone reference clones of BiRefNet & SAM-HQ (NOT imported by src/)
├── weights/                        # Downloaded pretrained checkpoints (~399 MB total)
│   ├── sam_hq_vit_tiny.pth         # 41 MB  — Light HQ-SAM checkpoint
│   ├── sam_vit_b_01ec64.pth        # 358 MB — Plain SAM ViT-B baseline checkpoint
│   └── hf_cache/                   # Cached ZhengPeng7/BiRefNet_lite weights (~178 MB)
├── data/
│   ├── samples/                    # 15 Wikimedia sample images + 1 MP4 clip + SOURCES.md license log
│   │   ├── product/                # product_00.jpg .. product_03.jpg
│   │   ├── thin/                   # thin_00.jpg .. thin_03.jpg
│   │   ├── camouflaged/            # camouflaged_00.jpg .. camouflaged_02.jpg
│   │   ├── portrait/               # portrait_00.jpg .. portrait_02.jpg
│   │   └── video/                  # sample_clip.mp4 (120 frames, 6.0s @ 20 FPS)
│   └── eval/                       # 48 labelled image/GT mask pairs (12 per category)
│       ├── camouflaged_nc4k/
│       ├── portrait_p3m/
│       ├── salient_duts/
│       └── thin_dis5k/
├── outputs/                        # Generated masks, RGBA cutouts, overlays, comparison grids, CSVs, demo MP4
├── docs/                           # README.md, RESULTS.md, VERIFICATION.md, ATTRIBUTION.md, SLIDES.md, etc.
└── .venv/                          # Python 3.11.13 virtual environment
```

### 1.2 Actual Entry Points
| Entry Point | Command | Purpose |
| :--- | :--- | :--- |
| **Web UI (Main Demo)** | `.venv/bin/python -m src.app` (or `make demo`) | Launches 4-tab Gradio Blocks app on `http://127.0.0.1:7860` |
| **CLI (Single Image)** | `.venv/bin/python -m src.cli --input <img_path> --output <dir> --mode auto` | Runs segmentation on one image and writes `_mask.png`, `_cutout.png`, `_overlay.png` |
| **Video Pipeline** | `.venv/bin/python -m src.video --input <mp4> --output <out_mp4>` | Runs frame-by-frame BiRefNet segmentation and exports green-screen MP4 |
| **Quantitative Eval** | `.venv/bin/python -m src.evaluate --eval-dir data/eval --out-dir outputs` (or `make eval`) | Benchmarks `birefnet`, `sam`, `hq_sam` on 48 image/mask pairs |
| **Test Suite** | `.venv/bin/python -m pytest -v -s tests/` (or `make test`) | Runs 10 integration/unit tests (`docs/test_log.txt`) |

### 1.3 Hardware, Acceleration, and Low-VRAM Engineering
Verified via `src.config.detect_hardware()` on this machine:
- **OS / Python:** Linux (`6.17.9-arch1-1-x86_64`), Python `3.11.13`
- **CPU:** 12th Gen Intel Core i5-12450HX (12 logical CPUs), 15 GiB RAM
- **GPU:** **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`5.67 GiB` usable VRAM reported by PyTorch)
- **Acceleration:** CUDA `13.2` with PyTorch `2.15.0+cu132` and **FP16 Mixed Precision** (`torch.amp.autocast(device_type="cuda", dtype=torch.float16)`) for BiRefNet.
- **How it fits in `< 8 GB` VRAM (`RuntimeConfig.auto()`):**
  1. Selects **`ZhengPeng7/BiRefNet_lite`** (`swin_v1_tiny`) instead of heavy `ZhengPeng7/BiRefNet` (`swin_v1_large`).
  2. Sets BiRefNet input resolution to **`768x768`** instead of `1024x1024` (overridable via `UFIS_BIREFNET_SIZE` env var).
  3. Selects **`sam_hq_vit_tiny.pth`** (Light HQ-SAM, 41 MB) instead of heavier `vit_b` / `vit_l` / `vit_h` HQ-SAM models.
  4. Enforces `batch_size=1`.
  5. **Active GPU Offloading (`_offload_others()`):** Keeps **at most one model on GPU VRAM at a time**, moving inactive models back to CPU RAM and calling `gc.collect()` + `torch.cuda.empty_cache()`.
  6. **Measured peak VRAM:** `2.739 GB` (verified in `docs/VERIFICATION.md`), leaving nearly 3 GB of headroom on the 5.67 GB GPU.

### 1.4 Implemented vs. Conceptual / Not Implemented (Strict Reality Check)
| Feature | Status | Exact Truth in Codebase |
| :--- | :--- | :--- |
| Automatic fine segmentation (BiRefNet_lite / BiRefNet) | **IMPLEMENTED** | `SegmentationPipeline._run_birefnet()` in `src/pipeline.py` |
| Interactive Box & Point prompt segmentation (HQ-SAM & Plain SAM) | **IMPLEMENTED** | `SegmentationPipeline._run_sam_family()` + Gradio Tab 2 (`Box-prompt refinement`) |
| Foreground color estimation (de-fringing edges) | **IMPLEMENTED** | Calls `refine_foreground()` from `third_party/BiRefNet/image_proc.py` |
| Side-by-side 3-model comparison grid | **IMPLEMENTED** | `create_comparison_grid()` + Gradio Tab 3 (`Compare models`) |
| Video frame-by-frame cutout MP4 | **IMPLEMENTED** | `process_video()` in `src/video.py` + Gradio Tab 4 (`Video`) |
| Quantitative evaluation (S-measure, max F-measure, MAE, IoU, Dice, inference time) | **IMPLEMENTED** | `src/evaluate.py` + `outputs/eval_summary.md` (48 pairs) |
| CLI & 4-tab Gradio Web UI | **IMPLEMENTED** | `src/cli.py` and `src/app.py` |
| Automatic BiRefNet -> HQ-SAM cascade (auto-refinement pipeline) | **NOT IMPLEMENTED** | Only `create_comparison_grid()` derives a comparison box from BiRefNet; `segment()` runs one chosen backend per call |
| Temporal smoothing / optical flow / tracking in video | **NOT IMPLEMENTED** | `src/video.py` explicitly returns `"temporal_consistency": "not_handled"`; frames are segmented independently |
| Custom model training / fine-tuning on new datasets | **NOT IMPLEMENTED** | Uses pretrained checkpoints only; no training loop in `src/` |
| Solar filament, cell/mitochondria, or railway CCTV pipelines | **NOT IMPLEMENTED** | Conceptual/motivated real-world domains only; no such datasets, weights, or CCTV stream handlers exist in the repo |

---

## Phase 2: Learn the Project From Zero

Think of this section as your personal crash course. Every technical concept is explained first in **everyday language (with an analogy)** and then in **technical terms**.

### 1. What is Image Segmentation?
- **Simple explanation (Analogy):** Imagine cutting a person out of a photograph using scissors. Drawing a rectangle around the person is *object detection* (it includes background inside the box). **Image segmentation** is tracing carefully along the exact outline of the person so every single pixel is labeled either "person" (foreground) or "not person" (background).
- **Technical definition:** Image segmentation is the pixel-level dense prediction task of partitioning an image $I \in \mathbb{R}^{H \times W \times 3}$ into semantically meaningful regions or assigning each pixel $(i, j)$ a foreground probability $p_{i,j} \in [0, 1]$ or class label.

### 2. What is Fine-Grained Image Segmentation?
- **Simple explanation (Analogy):** Cutting out a cardboard box with scissors is easy. Cutting out **windblown hair, a gold chain necklace, bicycle wheel spokes, or a fern leaf** without chopping off thin strands or leaving background halos inside tiny holes is *fine-grained* segmentation.
- **Technical definition:** Fine-grained (or dichotomous / high-resolution) image segmentation focuses on preserving high-frequency boundary structures—such as thin filaments, concave cutouts, semi-transparent hair strands, and sharp object contours—without boundary blurring or coarse polygon artifacts.

### 3. What Problem Are We Trying to Solve?
- **Simple explanation:** In practice, different segmentation problems normally require totally separate tools: one model for portrait hair, another for thin industrial/product objects, and another when you want to click on a specific hidden object in a cluttered scene. Furthermore, heavy models often crash on normal student laptops with 6 GB GPU memory.
- **Technical definition:** The project investigates whether a single unified, memory-efficient software pipeline (`< 8 GB` VRAM) can serve both **automatic high-detail segmentation** (salient, dichotomous, matting-style) and **interactive promptable segmentation** (for multi-object selection and camouflaged targets), while benchmarking their quantitative trade-offs on standard datasets.

### 4. Why Are Traditional Segmentation Approaches Insufficient?
- **Simple explanation:** Older segmentation methods (like basic thresholding, edge detection, GrabCut, or standard U-Net/Mask R-CNN/Plain SAM) struggle in two ways:
  1. **Blurry edges:** Downsampling inside convolutional/ViT networks loses crisp pixel details, so hair tips look blocky and tiny gaps inside chains get filled in.
  2. **Task rigidity:** Fully automatic models can pick the *wrong* object in a cluttered or camouflaged image, whereas purely interactive models require user clicks even for obvious single products.
- **Technical definition:** Traditional CNNs and standard promptable models like Plain SAM decode masks at coarse spatial resolutions (e.g., SAM's mask decoder upsamples from low-resolution ViT features without early high-resolution skip features), leading to boundary discretization errors on intricate structures, while single-paradigm models lack either spatial controllability (automatic models) or zero-click usability (prompt-only models).

### 5. What Does UFIS Mean?
- **Simple explanation:** **UFIS** stands for **Unified Fine Image Segmentation**—an umbrella name for our integrated system that brings automatic high-detail segmentation (`BiRefNet`) and prompt-guided high-quality segmentation (`HQ-SAM`) together under one API, CLI, Web UI, and evaluation suite.
- **Technical definition:** UFIS is a modular Python integration framework (`src/`) providing a unified inference interface (`segment()`), hardware-adaptive model management (`RuntimeConfig`), foreground color refinement, video processing, and standardized evaluation across heterogeneous fine-segmentation tasks.

### 6. What Are BiRefNet and HQ-SAM? (And What Does Each Model Do?)
- **BiRefNet (Bilateral Reference Network):**
  - *Simple explanation:* Think of BiRefNet as an expert automatic cutout artist. You hand it a photo with **no clicks or instructions**, and it looks at both the overall scene (global context) and zoomed-in edge details (gradient/local reference) simultaneously to produce a super-sharp cutout mask—great for hair, jewelry, watches, and leaves.
  - *Technical definition:* Introduced by Zheng et al. (CAAI AIR 2024), BiRefNet is a dichotomous image segmentation architecture using a Swin Transformer backbone (`swin_v1_tiny` in `BiRefNet_lite`) paired with a localization module and reconstruction module that fuse inward/outward **bilateral references** (high-level semantic features + low-level high-resolution image/gradient cues) to output high-resolution sigmoid probability maps.
- **HQ-SAM (High-Quality Segment Anything Model):**
  - *Simple explanation:* Meta's original **SAM** (Plain SAM) lets you click a point or draw a box around *any* object and segments it, even if it has never seen that object category before. However, Plain SAM's edges can look slightly jagged or blobby on thin objects. **HQ-SAM** upgrades SAM by adding a tiny "detail specialist" module inside its decoder so that when you draw a box or click points, the cutout edges are much sharper and cleaner—and using `Light HQ-SAM (vit_tiny)` makes it **4.3x faster** than Plain SAM (`vit_b`).
  - *Technical definition:* Introduced by Ke et al. (NeurIPS 2023), HQ-SAM keeps Meta SAM's frozen ViT image encoder and prompt encoder intact, and upgrades the mask decoder (`MaskDecoderHQ`) with a learnable **High-Quality Output Token** and **Global-Local Feature Fusion** combining early fine-grained ViT features with final semantic ViT features.

### 7. Why Use These Models Together & How Do Their Responsibilities Differ?
- **Simple explanation:** BiRefNet is like an **autopilot camera**—fantastic when the main subject is clear and has fine edges, with zero effort from the user. HQ-SAM is like **manual precision focus**—when there are multiple similar objects (two gold rings, and you only want the left one) or a camouflaged chameleon hiding in leaves, you point or draw a box and HQ-SAM segments *exactly* what you indicated.
- **Technical comparison:**

| Aspect | BiRefNet (`BiRefNet_lite`) | HQ-SAM (`vit_tiny`) | Plain SAM (`vit_b` Baseline) |
| :--- | :--- | :--- | :--- |
| **Mode in UFIS** | `auto` (zero-prompt) | `prompt` / `box` / `point` | `prompt` / `box` / `point` (baseline comparison) |
| **Backbone** | Swin-Tiny (`swin_v1_tiny`) | TinyViT (`vit_tiny`) | ViT-Base (`vit_b`) |
| **Input Resolution** | `768x768` (resized back to original) | `1024x1024` (handled by `SamPredictor`) | `1024x1024` (handled by `SamPredictor`) |
| **Precision** | FP16 autocast on CUDA | FP32 (`SamPredictor`) | FP32 (`SamPredictor`) |
| **Strength** | Finest edges, hair, thin structures, zero clicks | Isolating specific/camouflaged targets via prompts; fast (`0.11s`) | Zero-shot promptable baseline (`0.48s`) |
| **Weakness** | Can lock onto wrong salient region in heavy camouflage | Requires a box or point prompt for targeted selection | Slower (`4.3x` slower than Light HQ-SAM) and coarser edges |

### 8. How Does an Image Travel Through the Complete System?
1. **Upload:** User drops an image into Gradio (`src/app.py`) or passes a path to CLI (`src/cli.py`).
2. **Normalization:** `load_rgb_image()` converts it into an RGB `PIL.Image` and `uint8` NumPy array.
3. **Routing:** `SegmentationPipeline.segment()` checks the mode (`auto` -> BiRefNet; `prompt`/`box`/`point` -> HQ-SAM or Plain SAM).
4. **Memory Management:** `_offload_others()` ensures only the active model sits on the RTX 3050 GPU VRAM.
5. **Preprocessing & Inference:**
   - If **BiRefNet**: Image is resized to `768x768`, converted to a tensor, normalized with ImageNet mean/std, run through `model(tensor)[-1].sigmoid()` in FP16, and bilinearly interpolated back to original `(H, W)`.
   - If **HQ-SAM / SAM**: `predictor.set_image(image_rgb)` encodes the image; box/point coordinates are passed to `predictor.predict(..., return_logits=True)`, and sigmoid converts raw logits to `[0, 1]` probabilities.
6. **Thresholding:** `binary_mask = mask >= 0.5`.
7. **Post-Processing (Cutout & Overlay):**
   - `make_cutout_rgba()` optionally calls BiRefNet's `refine_foreground()` (Fast Blur Fusion foreground color estimation) to remove background color bleed along semi-transparent edges, then stacks RGB + 8-bit Alpha (`RGBA`).
   - `render_overlay()` blends a cyan/teal tint (`(30, 180, 220)`) over the segmented region and draws any green box or green/red prompt dots.
8. **Display / Save:** Gradio displays all three outputs (`Mask`, `Cutout (RGBA)`, `Overlay`) plus execution metadata (`backend`, `device`, `fp16`, `inference_time_s`).

### 9. Difference Between Original Image, Mask, Binary Mask, Overlay, and Cutout
- **Original Image (`H x W x 3`, RGB):** The raw input photograph.
- **Continuous Probability Mask (`H x W`, float `[0, 1]` / PNG `0..255`):** A grayscale map where `1.0` (pure white, `255`) means 100% foreground, `0.0` (pure black, `0`) means 100% background, and gray values (`0.01..0.99`) represent soft/uncertain edges like fine hair strands.
- **Binary Mask (`H x W`, boolean):** A strict yes/no mask produced by `mask >= 0.5` used for metrics like IoU and Dice.
- **Overlay (`H x W x 3`, RGB):** The original image tinted with a semi-transparent cyan highlight (`alpha=0.5`) over the predicted foreground (plus green boxes / green-or-red points if prompted) so humans can visually verify edge alignment.
- **Final Cutout (`H x W x 4`, RGBA):** A transparent-background PNG where the foreground object's edge colors are refined (`refine_foreground`) and its transparency (alpha channel) equals the segmentation mask.

### 10. Technologies and Libraries Used (and Why)
- **PyTorch (`torch==2.15.0+cu132`) & `torchvision`:** Deep learning tensor engine, CUDA GPU execution, FP16 mixed-precision `autocast`, and image transforms.
- **Hugging Face `transformers` & `huggingface-hub`:** Loads `ZhengPeng7/BiRefNet_lite` cleanly via `AutoModelForImageSegmentation.from_pretrained(..., trust_remote_code=True)` from local cache (`weights/hf_cache`).
- **`timm` & `einops`:** Vision transformer building blocks (Swin/TinyViT) and tensor reshaping required internally by BiRefNet and HQ-SAM.
- **Gradio (`gradio==6.33.0`):** Builds the interactive 4-tab web interface in pure Python (`gr.Blocks`, `gr.Image`, `gr.Video`, `gr.SelectData` click events).
- **OpenCV (`opencv-python`) & `Pillow`:** Image I/O, resizing, drawing prompt boxes/circles, video frame reading (`cv2.VideoCapture`), and PNG/RGBA saving.
- **`imageio` + `imageio-ffmpeg`:** Encodes segmented output frames into H.264 (`libx264`) `.mp4` videos.
- **`numpy`, `pandas`, `scipy`, `scikit-image`:** Array math, threshold metrics (`IoU`, `Dice`), and CSV/Markdown evaluation tables (`eval_summary.csv`, `eval_summary.md`).
- **`pytest`:** Automated testing (`tests/test_ufis.py`, 10 tests).

---

## Phase 3: Complete Code Walkthrough & Execution Trace

### 3.1 File-by-File Walkthrough

#### 1. `src/config.py` — Hardware Detection & Runtime Defaults
- **Responsibility:** Centralizes all directory paths (`PROJECT_ROOT`, `THIRD_PARTY_DIR`, `WEIGHTS_DIR`, `HF_CACHE_DIR`, `DATA_DIR`, `OUTPUTS_DIR`) and automatically adapts model size and precision to the machine's GPU VRAM.
- **Key Functions & Classes:**
  - `detect_hardware() -> dict`: Queries `torch.cuda.is_available()`, `torch.cuda.get_device_properties(0)`, and `torch.cuda.mem_get_info(0)` to report CPU count, PyTorch/CUDA versions, GPU name, and total/free VRAM.
  - `RuntimeConfig.auto() -> RuntimeConfig`: Checks if CUDA is absent or `vram_total_gb < 8.0` (`low_vram = True` on our 5.67 GB RTX 3050). When `low_vram` is True, it selects `ZhengPeng7/BiRefNet_lite`, `birefnet_input_size=(768, 768)`, `hq_sam_model_type="vit_tiny"` (`weights/sam_hq_vit_tiny.pth`), `sam_model_type="vit_b"` (`weights/sam_vit_b_01ec64.pth`), `use_fp16=True`, and `batch_size=1`.
- **Called by:** `src/pipeline.py` and `src/evaluate.py`.

#### 2. `src/pipeline.py` — The Brain of UFIS
- **Responsibility:** Loads all three models lazily, prevents Out-Of-Memory crashes on `< 8 GB` GPUs, runs inference, generates cutouts/overlays/comparison grids, and saves outputs.
- **Important Imports:** Adds `third_party/BiRefNet` and `third_party/sam-hq` to `sys.path` so it can import `refine_foreground` (from `BiRefNet/image_proc.py`) and `SamPredictor`, `sam_model_registry`, `sam_model_registry_baseline` (from `sam-hq/segment_anything`), plus `AutoModelForImageSegmentation` from `transformers`.
- **Key Functions & Class Methods:**
  - `load_rgb_image(image_input)`: Accepts a file path, `PIL.Image`, or `np.ndarray` (grayscale, RGB, or RGBA) and returns a standardized RGB `PIL.Image`.
  - `SegmentationPipeline._offload_others(keep)`: Moves any loaded model other than `keep` to `"cpu"`, runs `gc.collect()`, and calls `torch.cuda.empty_cache()`.
  - `load_birefnet()`, `load_hq_sam()`, `load_sam()`: Lazy-load weights only on first use (checking local `HF_CACHE_DIR` / `weights/` first) and record load durations in `self.load_times`.
  - `_run_birefnet(image_pil, input_size, model_id)`: Resizes to `768x768`, normalizes with ImageNet statistics, runs `model(tensor)[-1].sigmoid()` under `torch.amp.autocast('cuda', float16)`, bilinearly upsamples back to `(orig_h, orig_w)`, and returns a float32 `[0, 1]` mask.
  - `_run_sam_family(image_rgb, backend, box, points, point_labels, hq_token_only)`: Calls `predictor.set_image(image_rgb)`, converts box/point prompts to float32/int32 arrays (defaulting to a full-image box if neither is provided), runs `predictor.predict(..., multimask_output=False, return_logits=True)`, and applies numerically clipped sigmoid `1 / (1 + exp(-clip(logits, -40, 40)))`. Passes `hq_token_only=True` when `backend == "hq_sam"`.
  - `segment(image_path, mode="auto", box=None, points=None, point_labels=None, model_name=None, hq_token_only=True, refine_fg=True, threshold=0.5, input_size=None)`: Main unified entry point. Normalizes the backend choice (`auto` -> `birefnet`; `box`/`point`/`prompt` -> `hq_sam` unless `sam` is explicitly selected), runs inference, builds `binary_mask`, `cutout_rgba` via `make_cutout_rgba()`, and `overlay` via `render_overlay()`, and returns a dictionary `{"mask", "binary_mask", "cutout_rgba", "overlay", "meta"}`.
  - `make_cutout_rgba()`: Converts `[0, 1]` mask to `uint8` `[0, 255]` alpha and, if `refine_fg=True`, calls `refine_foreground()` (2-pass blur-fusion color estimation from BiRefNet) so foreground boundary pixels do not carry background halo colors.
  - `save_outputs(result, out_dir, stem)`: Saves `{stem}_mask.png` (`L`), `{stem}_cutout.png` (`RGBA`), and `{stem}_overlay.png` (`RGB`).
  - `create_comparison_grid(image_path, box=None, ...)`: Runs `BiRefNet`, `Plain SAM`, and `HQ-SAM` on the same image (auto-deriving a box from BiRefNet's mask via `_auto_foreground_box()` if `box` is `None`) and stitches a 4-panel comparison image (`Input + Box Prompt | Plain SAM | HQ-SAM | BiRefNet`).
- **Called by:** `src/app.py`, `src/cli.py`, `src/video.py`, `src/evaluate.py`.

#### 3. `src/app.py` — Interactive 4-Tab Gradio Web UI
- **Responsibility:** Provides the browser-based demo interface at `http://127.0.0.1:7860`.
- **Key Functions:**
  - `build_app() -> gr.Blocks`: Creates 4 tabs:
    1. **Auto segmentation:** Image upload, `Model Variant` dropdown (`birefnet`, `birefnet_lite`, `birefnet_general`), `Foreground Color Refinement` checkbox, `Segment Automatically` button -> outputs `Mask`, `Cutout (RGBA)`, `Overlay`, `Run Info`. Calls `_run_auto()`.
    2. **Box-prompt refinement:** Upload image (`prompt_raw`), live click-capture via `prompt_raw.select(_on_prompt_click)` supporting `Box (2 clicks)` or `Point` (`Foreground (+)` / `Background (-)`), manual `[x1,y1,x2,y2]` textbox, `Prompt Model` dropdown (`hq_sam`, `sam`), `HQ Token Only` checkbox, `Run Prompt Segmentation` & `Clear Prompts` buttons -> calls `_run_prompt()`.
    3. **Compare models:** Image upload + optional box -> calls `_run_compare()` -> `create_comparison_grid()`.
    4. **Video:** Video upload + `Max Frames` input (`default=150`) -> calls `_run_video()` -> `process_video()`.
  - `main()`: Builds the app and launches `app.launch(server_name="127.0.0.1", server_port=7860, share=False)`.

#### 4. `src/cli.py` — Command-Line Interface
- **Responsibility:** Headless single-image segmentation for scripts and quick terminal runs.
- **Key Functions:** `_parse_box()`, `_parse_points()`, `_parse_labels()`, `main()` -> parses `--input`, `--output`, `--mode`, `--model`, `--box`, `--points`, `--point-labels`, `--no-refine`, calls `segment()` + `save_outputs()`, and prints JSON `meta` + saved file paths.

#### 5. `src/video.py` — Frame-by-Frame Video Segmentation
- **Responsibility:** Segments an MP4/WebM clip frame by frame using `BiRefNet` and composites the foreground onto a solid green-screen background `(20, 170, 80)`.
- **Key Functions:**
  - `_composite_cutout(frame_rgb, mask, bg_color=(20, 170, 80))`: Blends foreground and green background using `alpha = clip(mask, 0, 1)`.
  - `process_video(input_path, output_path, max_frames=None, ...)`: Opens video with `cv2.VideoCapture`, crops odd width/height by 1 px if needed for `libx264` compatibility, runs `pipe.segment(..., mode="auto", model_name="birefnet", refine_fg=refine_fg)` on each frame, encodes `.mp4` via `imageio` (`libx264`, falling back to OpenCV `mp4v`), and returns stats (`num_frames`, `fps_source`, `elapsed_s`, `avg_fps`, `temporal_consistency: "not_handled"`).

#### 6. `src/evaluate.py` — Quantitative Benchmark Suite
- **Responsibility:** Runs automated evaluation across labelled `(image, ground_truth_mask)` pairs under `data/eval/` and produces `eval_per_image.csv`, `eval_summary.csv`, and `eval_summary.md`.
- **Key Functions:**
  - `compute_pair_metrics(pred_mask, gt_mask)`: Reuses `FMeasure`, `MAEMeasure`, and `SMeasure` directly from `third_party/BiRefNet/evaluation/metrics.py` and computes thresholded (`>= 0.5`) `iou` and `dice`.
  - `box_from_gt_mask(gt_mask, pad=4)`: Computes tight `[x1, y1, x2, y2]` bounding box around ground-truth pixels `+ 4 px` padding so SAM and HQ-SAM receive a fair spatial prompt.
  - `evaluate_dataset()`: Runs one model at a time across all 48 pairs (minimizing VRAM usage): `birefnet` in `auto` mode, `sam` and `hq_sam` in `box` mode.

#### 7. `tests/test_ufis.py` — Automated Verification Suite
- **Responsibility:** Contains 10 tests covering imports (`test_imports`), GPU model loading (`test_model_load`), output shapes/ranges (`test_inference_shape`), non-degenerate masks (`test_not_degenerate`), RGBA alpha fidelity (`test_cutout`), box-prompt IoU (`test_box_prompt`), CLI execution (`test_cli`), 10-frame video MP4 generation (`test_video`), metric correctness (`test_eval_metrics`), and Gradio app build (`test_app_smoke`).

### 3.2 Complete Execution Trace of One Image (UI -> Final Cutout)
Follow one image (`portrait_01.jpg`) through **Auto segmentation**:
1. User clicks **Segment Automatically** in Gradio (`src/app.py` line 186) -> invokes `_run_auto(image, "birefnet", True)`.
2. `_run_auto` calls `get_pipeline().segment(image_path=image, mode="auto", model_name="birefnet", refine_fg=True)` (`src/pipeline.py` line 378).
3. `SegmentationPipeline.segment()` calls `load_rgb_image(image)` -> ensures `PIL.Image` in `RGB` mode, and creates `image_rgb` NumPy array.
4. Mode `"auto"` + model `"birefnet"` resolves `hf_id = "ZhengPeng7/BiRefNet_lite"` (`src/config.py` line 86) and calls `self._run_birefnet()`.
5. `self.load_birefnet()` calls `self._offload_others("birefnet")`, loads `BiRefNet_lite` from `weights/hf_cache/` (`local_files_only=True`), sets `model.eval()`, and moves it to `"cuda"`.
6. `_run_birefnet()` resizes the image to `(768, 768)`, normalizes RGB channels, runs forward pass under `torch.amp.autocast("cuda", torch.float16)`, applies `.sigmoid()` on the final decoder map `model(tensor)[-1]`, and bilinearly interpolates back to the original `(H, W)` resolution -> float32 array `mask` in `[0.0, 1.0]`.
7. `segment()` computes `binary_mask = mask >= 0.5`.
8. `make_cutout_rgba()` quantizes `mask * 255` to `uint8` alpha and calls `refine_foreground(image_pil, mask_pil, device="cuda")` (`third_party/BiRefNet/image_proc.py`) to prevent background halo bleed, stacking `[fg_rgb, alpha_u8]` into `cutout_rgba`.
9. `render_overlay()` blends `(30, 180, 220)` tint over the image at `alpha=0.5`.
10. `_run_auto()` returns `mask_rgb`, `cutout_pil` (`RGBA`), `overlay`, and `info` string (`Backend: birefnet | Device: cuda | FP16: True | Time: ...s`) back to the three Gradio output image panels and status box.

---

## Phase 4: How to Run and Demonstrate the Project

### 4.1 Environment & Setup (Already Installed on This Machine)
- **OS:** Arch Linux (works on Linux with CUDA GPU; falls back cleanly to CPU if no CUDA GPU)
- **Python:** `3.11.13` inside `.venv/`
- **Virtual environment activation (optional if using `.venv/bin/python` directly):**
  ```bash
  cd /home/mikasa/Projects/UFIS/unified-fine-segmentation
  source .venv/bin/activate
  ```
- **If setting up from scratch on a fresh machine:**
  ```bash
  bash setup.sh   # or: make setup
  ```
  *(Do NOT re-run `setup.sh` before your presentation; `.venv/` and `weights/` are already set up and cached locally.)*

### 4.2 Exact Command to Start the Web Application
From `/home/mikasa/Projects/UFIS/unified-fine-segmentation`:
```bash
.venv/bin/python -m src.app
```
*(Or simply `make demo`)*

- **Expected Terminal Output:** You will see benign `FutureWarning` / `UserWarning` messages from `timm` and `tiny_vit_sam.py` (normal registry overwrite warnings from `sam-hq`), followed by Gradio serving locally:
  ```text
  * Running on local URL:  http://127.0.0.1:7860
  ```
  *(Note: We verified in this environment that `python -m src.app` starts cleanly and serves HTTP `200` on `http://127.0.0.1:7860/`.)*
- **Localhost URL to Open in Browser:** **`http://127.0.0.1:7860`**

### 4.3 Operating the Web UI (Upload, Buttons, Download/Save)
1. **Tab 1 — `Auto segmentation`:**
   - Click the **Input Image** upload box (or drag-and-drop an image).
   - Keep **Model Variant** at `birefnet` (defaults to `BiRefNet_lite` on this 6 GB GPU) and **Foreground Color Refinement** checked.
   - Click the orange primary button **Segment Automatically**.
   - Expected outputs: **Mask** (grayscale), **Cutout (RGBA)** (transparent background), **Overlay** (cyan highlight), and **Run Info** (e.g., `Backend: birefnet | Device: cuda | FP16: True | Time: 0.16s`). *(First run takes ~1–2s extra to load weights into VRAM; subsequent runs take ~0.15–0.25s.)*
2. **Tab 2 — `Box-prompt refinement`:**
   - Upload an image into **Upload Image (click to add prompts)**.
   - Choose **Click Mode**: `Box (2 clicks)` (click top-left corner, then bottom-right corner on the input image; watch the **Prompt Preview** panel update) or `Point` (`Foreground (+)` / `Background (-)`).
   - Keep **Prompt Model** on `hq_sam` and **HQ Token Only** checked.
   - Click **Run Prompt Segmentation** (or **Clear Prompts** to reset).
3. **Tab 3 — `Compare models`:**
   - Upload an image, optionally type `x1,y1,x2,y2` (or leave blank to auto-derive a box from BiRefNet), and click **Compare Plain SAM vs HQ-SAM vs BiRefNet**.
   - Outputs a 4-panel comparison image (`Input + Box Prompt | Plain SAM (Xs) | HQ-SAM (Ys) | BiRefNet (Zs)`).
4. **Tab 4 — `Video`:**
   - Upload a short clip (`data/samples/video/sample_clip.mp4`), keep **Max Frames** at `150` (`120` frames in sample clip), and click **Segment Video Frame-by-Frame**.
   - Outputs a green-screen cutout MP4 player and stats (`Frames: 120 | Source FPS: 20.0 | Avg Inference FPS: 6.25 | ... | Limitation: not_handled`).
5. **How to Download / Save Results:**
   - **In the Gradio Web UI:** Hover over any output image (`Mask`, `Cutout (RGBA)`, `Overlay`, `Comparison Grid`) or the output `Video` player and click the **Download icon** in the top-right corner of the panel to save the PNG/MP4 directly to your browser's Downloads folder.
   - **Via CLI (`src.cli`, saves directly to a project folder):**
     ```bash
     .venv/bin/python -m src.cli --input data/samples/portrait/portrait_01.jpg --output outputs/cli_demo --mode auto
     ```
     This writes `portrait_01_mask.png`, `portrait_01_cutout.png`, and `portrait_01_overlay.png` into `outputs/cli_demo/`.

### 4.4 Common Errors and Solutions
| Error / Symptom | Cause | Solution |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named 'gradio'` or `'segment_anything'` | Ran system `python` instead of `.venv/bin/python` | Always use `.venv/bin/python -m src.app` or `source .venv/bin/activate` first |
| `FileNotFoundError: HQ-SAM checkpoint missing` | Checkpoints not in `weights/` | Check `ls weights/` (`sam_hq_vit_tiny.pth`, `sam_vit_b_01ec64.pth`); run `bash setup.sh` if missing |
| `OSError: Port 7860 is already in use` | A previous Gradio instance is still running | Find & stop it (`pkill -f "src.app"`) or relaunch after closing the old terminal |
| `torch.cuda.OutOfMemoryError` | Other heavy GPU apps open (browser tabs, games, etc.) or `UFIS_BIREFNET_SIZE=1024` | Close other GPU-using apps; ensure `UFIS_BIREFNET_SIZE` is unset (`768x768` default uses `2.74 GB` peak) |
| First click on `Auto` or `Prompt` feels slow (~1–2s) | Lazy model loading from disk to GPU on first call | Expected one-time warmup; explain this to your professor and run a second image to show ~0.15s speed |

### 4.5 Best 3 Sample Images (+ 1 Video) for Your Live Demo
All pre-verified in `data/samples/`:
1. **`data/samples/portrait/portrait_01.jpg`** *(Portrait with windblown hair)* — **Best for Tab 1 (Auto) & Tab 3 (Compare models):** Clearly shows BiRefNet capturing individual flying hair strands while Plain SAM blurs/clips them and HQ-SAM improves significantly over Plain SAM.
2. **`data/samples/product/product_00.jpg`** *(Two twisted gold neckrings)* — **Best for Tab 1 (Auto) AND Tab 2 (Box-prompt refinement):**
   - In Tab 1 (`Auto`), BiRefNet preserves the tiny interior gaps inside the braided gold chains.
   - In Tab 2 (`Box-prompt refinement`), drawing a box around **only the left gold neckring** lets HQ-SAM isolate exclusively that one ring (`~20,270,300,768` or 2 clicks around it) while ignoring the right ring—proving *why* promptable HQ-SAM complements automatic BiRefNet.
3. **`data/samples/thin/thin_02.jpg`** *(Fern frond)* **or `data/samples/camouflaged/camouflaged_01.jpg`** *(Peppered moth on birch bark)* — **Best 3rd demo image:** `thin_02.jpg` shows serrated leaflet edges; `camouflaged_01.jpg` shows small-object detection on matching bark texture (and you can also contrast it with `outputs/comparisons/failure_camouflaged_nc4k_09.png` if explaining camouflage challenges).
4. **Bonus Video:** `data/samples/video/sample_clip.mp4` (`120` frames, `6s`) in Tab 4 (`Video`) to demonstrate live frame-by-frame green-screen cutout and honest `~6.25 FPS` performance reporting.

---

## Phase 5: Word-for-Word Presentation Script (10–15 Minutes)

> **Instructions for reading:** Speak at a steady, natural pace. Bold cues in brackets like **`[NEXT SLIDE]`** or **`[OPEN BROWSER]`** tell you exactly what to do with your laptop. Replace `[Professor's Name]` if desired, or simply say "Good morning, Sir/Ma'am."

---

### Section 1: Opening and Introduction (~45 seconds)
**`[SLIDE 1 — Title Slide: UFIS – Unified Fine Image Segmentation]`**

"Good morning, Sir. Today I will be presenting my final-year B.Tech project titled **UFIS — Unified Fine Image Segmentation**.

In simple terms, image segmentation means separating an object from its background at the pixel level—every pixel is classified as either foreground or background. Most people are familiar with cutting out simple, solid objects like a car or a person. Our project focuses on the much harder problem of **fine-grained image segmentation**—preserving delicate structures like individual hair strands, braided jewelry, thin wires, serrated leaves, and camouflaged targets—within one unified, laptop-friendly framework that integrates **BiRefNet** and **HQ-SAM**."

---

### Section 2: Problem Statement (~1 minute)
**`[SLIDE 1 / 2 — Problem Statement]`**

"Let me start with the core problem we wanted to solve.

Normally, high-detail image segmentation is fragmented across separate, task-specific tools. A model designed for portrait hair matting often struggles on camouflaged wildlife or industrial thin structures. On the other hand, interactive segmentation models require user clicks every single time, even when the user just wants an automatic cutout of a clear product photo.

Second, state-of-the-art segmentation models are typically very heavy and assume high-end server GPUs with 16 or 24 gigabytes of VRAM. Running multiple models side by side on a standard student laptop GPU—like my 6-gigabyte RTX 3050—easily leads to out-of-memory crashes.

So our problem statement is: *Can we design one unified, low-VRAM software framework that handles both automatic fine-detail segmentation and promptable interactive object isolation, while quantitatively evaluating where each underlying model succeeds or fails?*"

---

### Section 3: Motivation Behind UFIS (~45 seconds)
**`[SLIDE 2 — Motivation & Use Cases]`**

"The motivation behind UFIS comes from real-world scenarios where coarse bounding boxes or blurry cutouts are not good enough.

For example, in e-commerce product editing, you cannot lose the hollow spaces inside a gold chain. In portrait editing, clipping off flying hair makes the output look fake. And looking ahead to specialized domains—such as identifying thin solar filaments in astronomy, segmenting fine cell or mitochondria boundaries in biomedical imaging, or isolating suspicious objects in cluttered railway CCTV surveillance—you need two abilities at once: **sharp boundary precision** and **spatial control** over which object you want to extract."

---

### Section 4: Existing Approaches and Their Limitations (~1 minute)
**`[SLIDE 3 — Existing Approaches vs UFIS]`**

"If we look at existing approaches, they generally fall into two camps, and each has clear limitations.

First, **fully automatic saliency or dichotomous models** such as U²-Net or BiRefNet require zero user input and produce very sharp edges when the foreground object is prominent. However, because they have no spatial guidance, if a target is camouflaged or if there are two similar objects in the same frame, an automatic model may segment the wrong object or lock onto a brighter distracting leaf.

Second, **promptable foundation models** like Meta's Segment Anything Model—Plain SAM—allow you to draw a box or click points to select any object zero-shot. However, Plain SAM's mask decoder upsamples from coarse features, so on intricate boundaries like hair tips or thin meshes, Plain SAM often produces blurry or clipped edges and runs slower on a ViT-Base backbone.

That gap directly led us to our proposed solution."

---

### Section 5: Proposed Solution (~1 minute)
**`[SLIDE 3 / 4 — Proposed Solution]`**

"In **UFIS**, instead of forcing one single paradigm to do everything, we unify two complementary state-of-the-art architectures inside one integrated pipeline:

1. **For automatic fine-detail segmentation**, we integrate **BiRefNet**—specifically `BiRefNet_lite`—followed by Fast Blur-Fusion foreground color estimation (`refine_foreground`) to prevent background color halos along thin edges.
2. **For interactive, prompt-guided segmentation**, we integrate **HQ-SAM**—High-Quality Segment Anything, using `Light HQ-SAM (vit_tiny)`—which upgrades SAM's mask decoder with a High-Quality Output Token and fused early-plus-final Vision Transformer features.
3. **For fair scientific comparison**, we also include Meta's **Plain SAM (`vit_b`)** as an internal baseline inside the same pipeline.

All of this is wrapped in a hardware-adaptive runtime that fits comfortably under 6 GB of GPU memory, exposed through a Python API, a command-line interface, a video processor, an evaluation script, and a 4-tab Gradio web interface."

---

### Section 6: System Architecture (~1 minute 15 seconds)
**`[SLIDE 4 — System Architecture Diagram]`**

"Here is the system architecture of UFIS.

At the top, the user provides an input image or a video clip through either our Gradio web UI or the CLI.

The core `SegmentationPipeline` class in `src/pipeline.py` routes the request based on the selected mode:
- In **Auto mode**, the image goes to **BiRefNet_lite** running in FP16 mixed precision at `768x768` resolution, and the output map is bilinearly resized back to the original image dimensions.
- In **Prompt mode** (`box` or `point`), the image and user coordinates go to **HQ-SAM** (or Plain SAM if selected for comparison).

Crucially, before loading or running any model on GPU, our `_offload_others()` memory manager moves any previously active model back to CPU memory and clears the CUDA cache. That ensures **at most one model resides in GPU VRAM at a time**.

Finally, the resulting continuous probability mask in `[0, 1]` goes through thresholding to produce a binary mask, `make_cutout_rgba()` with foreground color refinement to create a transparent PNG cutout, and `render_overlay()` to produce a tinted visual inspection image."

---

### Section 7: Technologies and Models Used (~1 minute)
**`[SLIDE 5 — Tech Stack & Models]`**

"Let me briefly highlight the key models and technologies powering the system:

- **BiRefNet (`ZhengPeng7/BiRefNet_lite`):** Uses a `swin_v1_tiny` backbone and a Bilateral Reference architecture that combines global semantic localization with high-resolution gradient/image detail reconstruction.
- **HQ-SAM (`sam_hq_vit_tiny.pth`, 41 MB):** Uses a lightweight `TinyViT` encoder and `MaskDecoderHQ`, fusing early fine-grained ViT features with final semantic features via a learnable HQ Output Token.
- **Plain SAM (`sam_vit_b_01ec64.pth`, 358 MB):** Serves as our baseline for comparing edge quality and inference speed.
- **Software stack:** Python 3.11, PyTorch 2.15 with CUDA 13.2 and FP16 `autocast`, Hugging Face `transformers`, `timm`, OpenCV, Pillow, `imageio-ffmpeg` for MP4 encoding, `pandas` for metric reporting, `pytest` for 10 automated tests, and **Gradio 6.33** for the 4-tab web interface.

Importantly, we did not modify the third-party model repositories; our integration code in `src/` cleanly imports and orchestrates them."

---

### Section 8: Detailed Working Methodology (~1 minute 15 seconds)
**`[SLIDE 6 — Methodology & Code Walkthrough]`**
**`[OPTIONAL: Briefly show src/config.py and src/pipeline.py in your editor]`**

"Let me walk through how our methodology handles hardware constraints and execution step by step.

First, at startup, `src/config.py` runs `detect_hardware()`. Because this laptop has an NVIDIA RTX 3050 with 5.67 GB of usable VRAM—which is under 8 GB—`RuntimeConfig.auto()` automatically switches to `BiRefNet_lite`, enables FP16 `autocast`, sets BiRefNet resolution to `768x768`, sets `batch_size=1`, and selects `Light HQ-SAM (vit_tiny)`. With GPU model offloading, our measured peak VRAM allocation across multi-model runs is only **2.739 GB**.

During **BiRefNet inference**, the RGB image is resized to `768x768`, ImageNet-normalized, passed through the network in FP16 with `torch.no_grad()`, passed through a sigmoid activation, and upsampled back to the original height and width.

During **HQ-SAM inference**, `SamPredictor.set_image()` extracts image embeddings, encodes the user's bounding box or foreground/background points, runs `MaskDecoderHQ` with `hq_token_only=True`, and converts raw logits into `[0, 1]` probabilities.

For **RGBA cutout generation**, we don't just copy the raw image pixels with an alpha channel—we pass the image and mask into `refine_foreground()`, which uses two-pass blur-fusion estimation to strip background color bleed off thin edges."

---

### Section 9: Complete Workflow Demonstration (~3–4 minutes)
**`[SWITCH FROM SLIDES TO TERMINAL & BROWSER]`**

"Now let me show you the live working system.

First, in my terminal, I launch the Gradio application using `.venv/bin/python -m src.app`, which starts our local server at `http://127.0.0.1:7860`."

**`[OPEN BROWSER TO http://127.0.0.1:7860]`**

"As you can see, the interface has four tabs: **Auto segmentation**, **Box-prompt refinement**, **Compare models**, and **Video**.

Let's start in **Tab 1: Auto segmentation**. I will upload `portrait_01.jpg`—a challenging portrait with fine windblown hair strands against a sunset sky—and click **Segment Automatically**."

*(Wait ~0.2–1.5s for results)*

"In fractions of a second on GPU, we get three synchronized outputs: the grayscale **Mask**, the transparent **Cutout (RGBA)**, and the cyan **Overlay**, along with the run stats showing `birefnet`, `cuda`, `fp16=True`, and the inference time. Notice how individual fine hair strands are preserved in the alpha mask instead of being cut off as a blunt blob.

Next, let's test **Tab 2: Box-prompt refinement** to show why interactive prompting matters. I will upload `product_00.jpg`, which contains *two* twisted gold neckrings side by side. Suppose a user only wants the **left** neckring. An automatic model segments both. Here, I click two corners around only the left ring to draw a green bounding box, keep `hq_sam` selected, and click **Run Prompt Segmentation**."

*(Wait for result)*

"As shown in the overlay and cutout, HQ-SAM isolates exclusively the left braided gold neckring while completely ignoring the right one.

Now let's switch to **Tab 3: Compare models**. I will upload `portrait_01.jpg` again and click **Compare Plain SAM vs HQ-SAM vs BiRefNet**. Because I left the box blank, the pipeline derives a bounding box from BiRefNet so both Plain SAM and HQ-SAM receive the exact same target box."

*(Wait for 4-panel grid)*

"Looking side by side from left to right: Plain SAM (`vit_b`) is the slowest and blurs or clips the fine hair tips; HQ-SAM (`vit_tiny`) produces much crisper edges and runs roughly 4x faster; and BiRefNet achieves the sharpest strand-level detail automatically with zero clicks.

Finally, in **Tab 4: Video**, we can upload our 120-frame sample clip `sample_clip.mp4` and click **Segment Video Frame-by-Frame**. It processes all 120 frames on this RTX 3050 in about 19 seconds—roughly **6.25 FPS**—and outputs a green-screen cutout MP4. I also transparently report in the UI that temporal consistency is currently not modeled across frames."

*(Note: See Phase 6 below for the exact click-by-click script for this demo.)*

---

### Section 10: Results and Their Interpretation (~1 minute 30 seconds)
**`[SLIDE 7 & 8 — Quantitative Evaluation Table & Failure Cases]`**

"Beyond visual demos, we ran a quantitative evaluation using `src/evaluate.py` across **48 labelled image-and-mask pairs**—12 images from each of four public benchmarks:
- `DIS5K` for thin dichotomous structures,
- `NC4K` for camouflaged objects,
- `P3M-10K` for portrait and hair matting, and
- `DUTS` for salient objects.

In our evaluation protocol, BiRefNet ran completely automatically, while Plain SAM and HQ-SAM received tight bounding boxes derived from the ground-truth masks. We measured S-measure, max F-measure, Mean Absolute Error, IoU, Dice, and inference time.

Three clear findings stand out from our results:
1. **BiRefNet leads on automatic high-detail tasks:** On portraits (`P3M-10K`), `BiRefNet_lite` reached **0.9911 IoU** and **0.9850 S-measure**; on thin structures (`DIS5K`), it reached **0.8000 IoU** compared to `0.6398` for HQ-SAM and `0.5904` for Plain SAM.
2. **HQ-SAM clearly beats Plain SAM:** Overall, Light HQ-SAM (`vit_tiny`) outperformed Plain SAM (`vit_b`)—achieving `+16.9%` higher IoU on portraits and `+4.9%` higher IoU on thin structures—while running **4.3 times faster** (`0.1115s` vs `0.4752s` per image).
3. **Why both modes are necessary (Camouflage failure analysis):** On camouflaged images (`NC4K`), unprompted BiRefNet dropped to **0.4112 IoU**—for example, on the camouflaged chameleon (`0.000` IoU) and pygmy seahorse (`0.000` IoU), where BiRefNet locked onto a bright foreground leaf or coral branch instead of the hidden animal. Giving a bounding box prompt to HQ-SAM or Plain SAM recovered the target, raising average camouflaged IoU to **0.6118–0.6474**."

---

### Section 11: Real-World Applications (~45 seconds)
**`[SLIDE 9 — Applications]`**

"In terms of real-world impact, the capabilities we demonstrated directly support e-commerce product cutouts, portrait/media background replacement, and fine-structure graphics extraction.

More broadly, as potential future domains where this dual architecture is relevant—once trained or fine-tuned on domain-specific data—it can support **biomedical microscopy** such as cell and mitochondria segmentation, **solar physics** such as solar filament segmentation, and **railway CCTV surveillance** where an operator or detector provides a box prompt to isolate suspicious objects in cluttered scenes."

---

### Section 12: Advantages and Limitations (~45 seconds)
**`[SLIDE 9 / 10 — Advantages & Limitations]`**

"To summarize the key advantages of our system:
- It unifies automatic and promptable segmentation in one codebase, API, CLI, and 4-tab UI.
- It runs comfortably under 6 GB VRAM (`2.739 GB` peak) via `lite`/`tiny` variants, FP16 autocast, and CPU offloading.
- Every claim is backed by automated pytest checks (`10/10` passing) and a reproducible 48-image evaluation table.

And to be completely transparent about current limitations:
1. **No temporal consistency in video:** Frames are segmented independently, so thin objects like bicycle spokes show slight flicker and throughput is `6.25 FPS` rather than real-time `20+ FPS`.
2. **Lite resolution trade-off:** We run `BiRefNet_lite` at `768x768` rather than full `BiRefNet` at `1024x1024` or `BiRefNet_HR` (`2048x2048`) to fit within 6 GB VRAM.
3. **Manual mode switching:** Currently, the user selects either `auto` or `prompt` mode; we do not yet run an automatic two-stage BiRefNet-to-HQ-SAM cascade."

---

### Section 13: Future Scope (~30 seconds)
**`[SLIDE 10 — Future Scope]`**

"For future work, three clear upgrades would extend this project significantly:
1. Adding **optical-flow or SAM-2 memory-based temporal propagation** to eliminate video flicker and boost FPS.
2. Adding an **automatic proposal-to-prompt cascade**, using an open-vocabulary detector like GroundingDINO or coarse saliency boxes to automatically prompt HQ-SAM on camouflaged scenes.
3. **Domain-specific fine-tuning and validation** on specialized datasets such as cell/mitochondria microscopy, solar filament imagery, and railway surveillance footage."

---

### Section 14: Conclusion (~30 seconds)
**`[SLIDE 10 — Conclusion & References]`**

"In conclusion, UFIS demonstrates that combining automatic bilateral-reference segmentation (`BiRefNet`) with lightweight promptable high-quality segmentation (`HQ-SAM`) in a memory-aware architecture provides both sharp fine-edge accuracy and targeted spatial control on everyday consumer hardware.

Our full code, 10 passing integration tests, and 48-image evaluation results are verified and reproducible. Thank you, Sir. I am now happy to answer any questions."

---

## Phase 6: Step-by-Step Live Demonstration Script

Use this cheat-sheet right next to your laptop during the live demo.

### Demo Step 1 — Launch the App
- **What I do:** Open terminal in `/home/mikasa/Projects/UFIS/unified-fine-segmentation`, run `.venv/bin/python -m src.app`, then open Google Chrome/Firefox to `http://127.0.0.1:7860`.
- **What I say:** *"I am launching our Gradio web server locally on port 7860. Notice the hardware config automatically detects our 6 GB RTX 3050 GPU and configures `BiRefNet_lite` in FP16 along with `Light HQ-SAM`."*
- **What should happen:** Terminal prints the local URL `http://127.0.0.1:7860`; browser displays **Unified Fine Image Segmentation** with 4 tabs (`Auto segmentation`, `Box-prompt refinement`, `Compare models`, `Video`).

### Demo Step 2 — Automatic Hair/Portrait Segmentation (Tab 1)
- **What I do:** Stay on **Auto segmentation**. Upload `data/samples/portrait/portrait_01.jpg`. Confirm **Model Variant** is `birefnet` and **Foreground Color Refinement** is checked. Click **Segment Automatically**.
- **What I say:** *"Here I upload a portrait with windblown hair—a classic failure case for coarse models—and click Segment Automatically. Internally, BiRefNet resizes to 768x768, runs in FP16 on CUDA, resizes the probability map back to original dimensions, and runs `refine_foreground` to clean color bleed along the edges."*
- **What should happen:** Within ~1–2s (first load) or ~0.2s (warm), **Mask** shows crisp white hair strands on black background, **Cutout (RGBA)** shows the woman cleanly cut out on transparent background, **Overlay** shows cyan tint matching the hair outline, and **Run Info** prints `Backend: birefnet | Device: cuda | FP16: True | Time: ...s`.

### Demo Step 3 — Automatic Product & Thin-Structure Check (Tab 1, Optional Quick Second Run)
- **What I do:** Click the `x` on Input Image, upload `data/samples/product/product_00.jpg` (two gold neckrings), and click **Segment Automatically**.
- **What I say:** *"Now watch what happens on braided jewelry (`product_00.jpg`). Notice the narrow interior gaps inside the twisted gold links are cleanly preserved as background black in the mask—and notice that automatic mode segments **both** rings."*
- **What should happen:** Both gold rings appear cleanly segmented with hollow gaps preserved.

### Demo Step 4 — Interactive Box-Prompt Refinement (Tab 2)
- **What I do:** Click the **Box-prompt refinement** tab. Upload `data/samples/product/product_00.jpg` into **Upload Image (click to add prompts)**. Ensure **Click Mode** is `Box (2 clicks)` and **Prompt Model** is `hq_sam`. Click just above-left of the **left gold neckring**, then click just below-right of the **left gold neckring**. Verify the green rectangle in **Prompt Preview** covers only the left ring, then click **Run Prompt Segmentation**.
- **What I say:** *"Suppose we only want the left ring. In Tab 2, I click two corners to define a bounding box around the left ring and run HQ-SAM. HQ-SAM encodes the box prompt and uses its High-Quality Output Token to segment only the selected ring, leaving the right ring completely unsegmented."*
- **What should happen:** **Mask**, **Cutout**, and **Overlay** contain *only* the left gold ring; **Run Info** displays `Backend: hq_sam | Box: [...] | Points: 0 | Time: ...s`.

### Demo Step 5 — Side-by-Side Model Comparison (Tab 3)
- **What I do:** Click the **Compare models** tab. Upload `data/samples/portrait/portrait_01.jpg`. Leave **Optional Box** blank. Click **Compare Plain SAM vs HQ-SAM vs BiRefNet**.
- **What I say:** *"To prove the architectural difference visually, Tab 3 runs all three models on the same image—first Plain SAM (`vit_b`), then Light HQ-SAM (`vit_tiny`), and BiRefNet (`BiRefNet_lite`)—with automatic GPU offloading between them so VRAM stays safe."*
- **What should happen:** A 4-panel horizontal image appears: `Input + Box Prompt` | `Plain SAM (0.4Xs)` | `HQ-SAM (0.1Xs)` | `BiRefNet (0.1Xs)`. You can point out that Plain SAM is ~4x slower with blobby hair edges, HQ-SAM is sharper and faster, and BiRefNet preserves the finest hair strands.

### Demo Step 6 — Video Segmentation (Tab 4)
- **What I do:** Click the **Video** tab. Upload `data/samples/video/sample_clip.mp4`. Keep **Max Frames** at `150`. Click **Segment Video Frame-by-Frame**.
- **What I say:** *"Finally, Tab 4 applies BiRefNet frame-by-frame to a 120-frame video clip. On our 6 GB RTX 3050 it runs at around 6.25 FPS and composites the subject onto a green screen. As noted honestly in Video Stats, temporal smoothing across frames is not modeled, so you can observe minor edge flicker on moving spokes."*
- **What should happen:** After ~19 seconds, **Cutout Video Output** plays the green-screen cutout video and **Video Stats** prints `Frames: 120 | Source FPS: 20.0 | Avg Inference FPS: ~6.25 | ... | Limitation: not_handled`.

> **Important honesty rule during the demo:** Never claim the video runs in real time (it runs at `6.25 FPS`), never claim BiRefNet automatically triggers HQ-SAM, and never claim the demo images are solar/cell/CCTV images—state clearly what each sample is.

---

## Phase 7: How to Explain and Defend Results

### 7.1 Interpreting the Mask & Output Images
1. **What does a good segmentation result look like?**
   - Sharp boundaries hugging the true object silhouette with **no jagged staircase edges**, **no background halos** (colored fringes) around hair/fur, **clean holes** inside closed loops (like chain links or handles), and **zero false-positive blobs** in the background.
2. **How to interpret the grayscale Mask (`_mask.png`):**
   - **White pixels (`255` / probability `1.0`):** Model is confident these pixels belong to the **foreground object**.
   - **Black pixels (`0` / probability `0.0`):** Model is confident these pixels belong to the **background**.
   - **Gray pixels (`1`–`254` / `0.01`–`0.99`):** **Soft / partial foreground confidence**—crucial for fine hair strands, semi-transparent edges, and anti-aliased boundaries!
3. **Comparing Original Image vs. Mask vs. Overlay vs. Cutout:**
   - Look at the **Overlay** first to verify alignment: does the cyan tint stay strictly inside the object without spilling onto the wall/sky or missing thin tips?
   - Look at the **Cutout (RGBA)** next to verify edge color quality: `refine_foreground` prevents dark/blue sky pixels from tinting blonde/brown hair edges.
4. **Why our output is useful:**
   - Producing an RGBA cutout (`_cutout.png`) makes the output immediately usable for graphic design, background replacement, or video compositing, while the continuous float `[0, 1]` mask preserves soft edges rather than destroying them with hard thresholding.

### 7.2 Actual Quantitative Metrics Implemented in `src/evaluate.py`
Yes—**quantitative evaluation IS implemented and already run** on **48 labelled image/ground-truth pairs** (12 images each from `DIS5K`, `NC4K`, `P3M-10K`, and `DUTS`). Here is every metric we actually compute and its exact meaning:

1. **IoU (Intersection over Union / Jaccard Index)** — *Computed on binary mask (`pred >= 0.5`):*  
   $$\text{IoU} = \frac{|P \cap G|}{|P \cup G|}$$
   Measures overlap between predicted foreground $P$ and ground truth $G$. Higher is better (`1.0` = perfect).
2. **Dice Coefficient (F1 on binary masks)** — *Computed on binary mask (`pred >= 0.5`):*  
   $$\text{Dice} = \frac{2 |P \cap G|}{|P| + |G|}$$
   Similar to IoU, slightly more forgiving on small overlap differences. Higher is better (`1.0` = perfect).
3. **S-measure ($S_\alpha$, Structure-measure)** — *Reused from `third_party/BiRefNet/evaluation/metrics.py`:*  
   Evaluates structural similarity (both object-level and region-level structure) on continuous `[0, 1]` masks. Higher is better (`1.0` = perfect).
4. **max F-measure ($\max F_\beta$ with $\beta^2 = 0.3$)** — *Reused from BiRefNet metrics:*  
   Combines Precision and Recall across thresholds (weighting Precision higher via $\beta^2=0.3$):
   $$F_\beta = \frac{(1 + \beta^2) \cdot \text{Precision} \cdot \text{Recall}}{\beta^2 \cdot \text{Precision} + \text{Recall}}$$
   *(Note: Precision and Recall are computed internally inside `FMeasure` across 255 thresholds to produce `max_fm` and `adp_fm`, while **standalone Precision, Recall, and raw Pixel Accuracy are NOT exported as separate columns** in `eval_summary.csv`.)*
5. **MAE (Mean Absolute Error):**  
   $$\text{MAE} = \frac{1}{H \times W} \sum_{i,j} |P_{i,j} - G_{i,j}|$$
   Average per-pixel probability error against ground truth. **Lower is better** (`0.0` = perfect).
6. **Inference Time (`time_s`):** Wall-clock seconds per image measured via `time.perf_counter()` inside `SegmentationPipeline.segment()`.

### 7.3 Exact Observed Results (`outputs/eval_summary.md` — 48 Pairs)
*Protocol: `BiRefNet_lite` ran **automatically** (`mode="auto"`). `HQ-SAM` (`vit_tiny`) and `Plain SAM` (`vit_b`) received a tight GT-derived bounding box (`+4 px` pad).*

| Category (12 pairs each) | Model | S-measure ↑ | max F-measure ↑ | MAE ↓ | IoU ↑ | Dice ↑ | Time (s) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `camouflaged_nc4k` | `birefnet` (auto) | 0.6555 | 0.5349 | 0.0896 | 0.4112 | 0.4878 | 0.2491 |
| `camouflaged_nc4k` | `hq_sam` (box) | 0.7792 | 0.8041 | 0.1003 | 0.6118 | 0.7197 | 0.1238 |
| `camouflaged_nc4k` | `sam` (box) | **0.7999** | **0.8151** | 0.1021 | **0.6474** | **0.7369** | 0.5099 |
| `portrait_p3m` | `birefnet` (auto) | **0.9850** | **0.9966** | **0.0061** | **0.9911** | **0.9955** | 0.1575 |
| `portrait_p3m` | `hq_sam` (box) | 0.9634 | 0.9838 | 0.0268 | 0.9602 | 0.9788 | **0.0936** |
| `portrait_p3m` | `sam` (box) | 0.8490 | 0.9488 | 0.1386 | 0.7915 | 0.8261 | 0.4522 |
| `salient_duts` | `birefnet` (auto) | **0.9486** | **0.9526** | **0.0147** | **0.8972** | **0.9432** | 0.1505 |
| `salient_duts` | `hq_sam` (box) | 0.9163 | 0.9203 | 0.0319 | 0.8390 | 0.9072 | **0.0820** |
| `salient_duts` | `sam` (box) | 0.9022 | 0.9380 | 0.0509 | 0.7842 | 0.8719 | 0.4432 |
| `thin_dis5k` | `birefnet` (auto) | **0.8744** | **0.8959** | **0.0536** | **0.8000** | **0.8667** | 0.1850 |
| `thin_dis5k` | `hq_sam` (box) | 0.7774 | 0.8261 | 0.1119 | 0.6398 | 0.7459 | **0.1466** |
| `thin_dis5k` | `sam` (box) | 0.7236 | 0.8308 | 0.1785 | 0.5904 | 0.6816 | 0.4955 |
| **OVERALL (48 pairs)** | **`birefnet` (auto)** | **0.8659** | 0.8450 | **0.0410** | **0.7748** | 0.8233 | 0.1855 |
| **OVERALL (48 pairs)** | **`hq_sam` (box)** | 0.8591 | **0.8836** | 0.0677 | 0.7627 | **0.8379** | **0.1115** |
| **OVERALL (48 pairs)** | **`sam` (box)** | 0.8187 | 0.8832 | 0.1175 | 0.7034 | 0.7791 | 0.4752 |

### 7.4 Defending Failure Cases & Limitations Honestly
- **Why did BiRefNet score `0.4112` IoU on `camouflaged_nc4k` (including `0.000` on `camouflaged_nc4k_09` chameleon and `camouflaged_nc4k_07` seahorse)?**  
  Because BiRefNet has no spatial prompt—when an animal matches its background texture, BiRefNet locks onto the most visually salient object (like a bright leaf or coral branch). Providing a box prompt to HQ-SAM solves this localization ambiguity (`0.6118` IoU).
- **Why did BiRefNet fail on `thin_dis5k_02.jpg` (canvas tote bag, `IoU=0.147`)?**  
  The off-white canvas body matched the cream curtain behind it in brightness and vertical folds, so unprompted BiRefNet segmented only the dark blue handles, whereas box-prompted HQ-SAM captured the whole bag.
- **Why didn't we compute Pixel Accuracy?**  
  Pixel accuracy is misleading in segmentation when background covers 90%+ of an image (a model predicting all-black could still get 90% accuracy). IoU, Dice, S-measure, F-measure, and MAE are far more informative standard metrics.

---

## Phase 8: Professor's Viva Questions (40 Questions Across 8 Categories)

> **Golden Rule if you genuinely don't know an answer:** Never guess or invent numbers. Say: *"Sir, I would need to verify that exact internal parameter in the upstream model code rather than guessing, though at the pipeline level I can explain how it behaves..."*

---

### Category A: Basic Image Processing & Segmentation

**Q1. What is the difference between image classification, object detection, semantic segmentation, and instance segmentation?**
- **Beginner:** Classification says *what* is in the photo ("cat"); detection draws a *box* around it; semantic segmentation colors every pixel of "cat"; instance segmentation gives each separate cat its own distinct color/mask.
- **Technical:** Classification outputs image-level class logits; detection predicts bounding boxes $(x_1, y_1, x_2, y_2)$ + classes; semantic segmentation assigns per-pixel class labels without separating same-class instances; instance segmentation separates individual object instances at pixel resolution (e.g., box-prompted HQ-SAM isolating only one of two rings).
- **If unsure:** Explain clearly using the two gold rings example (`product_00.jpg`): automatic segmentation grabs both rings, while box-prompted HQ-SAM isolates one instance.

**Q2. What is an RGBA image and why do we export a 4-channel cutout instead of 3-channel RGB?**
- **Beginner:** RGB has Red, Green, and Blue. RGBA adds a 4th channel called **Alpha** that controls transparency—so you can paste the cutout onto any new background without a white or black box around it.
- **Technical:** `make_cutout_rgba()` creates an `H x W x 4` `uint8` tensor stacking the foreground RGB channels with `alpha = round(clip(mask, 0, 1) * 255)`, encoding continuous boundary opacity in lossless PNG format.
- **If unsure:** State that the A channel stores transparency derived directly from the `[0, 1]` segmentation mask.

**Q3. Why do we convert images to RGB and normalize them with `[0.485, 0.456, 0.406]` and `[0.229, 0.224, 0.225]`?**
- **Beginner:** Different files might be grayscale or RGBA, so we standardize them to RGB. Those numbers are the standard ImageNet color averages so the pretrained neural network sees pixel values in the range it was trained on.
- **Technical:** `load_rgb_image()` ensures 3-channel `RGB`, and `transforms.Normalize(mean, std)` centers inputs to zero mean and unit variance matching the ImageNet pretraining statistics of BiRefNet's Swin backbone.
- **If unsure:** Say it standardizes channel layout and scales pixel values to match the pretrained backbone's training distribution.

**Q4. What is a Sigmoid function and why do both BiRefNet and SAM/HQ-SAM apply it at the end?**
- **Beginner:** Neural networks output raw unbounded scores (logits) like `-5` or `+12`. Sigmoid squashes any number smoothly into a probability between `0` and `1` so we can interpret it as background (`0`) vs foreground (`1`).
- **Technical:** $\sigma(z) = \frac{1}{1 + e^{-z}}$ maps raw decoder logits $z \in (-\infty, +\infty)$ to $[0, 1]$ foreground probabilities. In `_run_sam_family()`, we clip logits to `[-40, 40]` before computing sigmoid to prevent floating-point overflow.
- **If unsure:** State that sigmoid converts raw network logits into `[0, 1]` probabilities.

**Q5. Why use bilinear interpolation (`mode="bilinear"`) when resizing BiRefNet's predicted mask back to the original image size?**
- **Beginner:** BiRefNet predicts at `768x768`, while the original photo might be `2000x1500`. Bilinear interpolation smoothly stretches the grayscale probability map back to the original dimensions without jagged pixel blocks.
- **Technical:** Because the output of `model(tensor)[-1].sigmoid()` is a continuous `[0, 1]` float map, `F.interpolate(..., size=(orig_h, orig_w), mode="bilinear", align_corners=False)` preserves smooth soft-edge transitions before optional thresholding.
- **If unsure:** Explain that nearest-neighbor would look blocky on continuous probability masks, whereas bilinear preserves smooth gradients.

---

### Category B: UFIS Project-Specific Questions

**Q6. What does "Unified" mean in UFIS if BiRefNet and HQ-SAM are separate models?**
- **Beginner:** "Unified" means one single application, one Python API (`segment()`), one CLI, and one UI where a user can handle both zero-click fine cutouts (`BiRefNet`) and prompt-guided targeted cutouts (`HQ-SAM`) without switching codebases or environments.
- **Technical:** UFIS provides a unified `SegmentationPipeline` abstraction (`src/pipeline.py`), shared hardware/VRAM management (`src/config.py`), unified output schema (`mask`, `binary_mask`, `cutout_rgba`, `overlay`, `meta`), and a unified evaluation harness (`src/evaluate.py`) across heterogeneous segmentation paradigms.
- **If unsure:** Emphasize unified interface, shared post-processing, and shared low-VRAM orchestration rather than claiming one single neural weight file.

**Q7. Did you train BiRefNet or HQ-SAM yourself?**
- **Beginner:** No, Sir. Both models use official pretrained weights released by the original authors. Our work was building the unified integration, adapting it to run under 6 GB VRAM, adding the 4-tab Gradio UI, CLI, video script, and running the 48-image evaluation.
- **Technical:** We use unmodified upstream architectures (`third_party/BiRefNet`, `third_party/sam-hq`, `third_party/segment-anything`) with `ZhengPeng7/BiRefNet_lite`, `sam_hq_vit_tiny.pth`, and `sam_vit_b_01ec64.pth`, focusing on system integration, memory management, and cross-task empirical benchmarking.
- **If unsure:** Always be 100% honest—never claim custom training that wasn't performed.

**Q8. Why did you keep Plain SAM (`vit_b`) in the project if HQ-SAM is already an upgraded SAM?**
- **Beginner:** To prove scientifically that HQ-SAM actually helps! Without Plain SAM as a baseline, we couldn't demonstrate the edge improvement and 4.3x speedup visually in Tab 3 or numerically in our evaluation table.
- **Technical:** Including `sam_vit_b_01ec64.pth` via `sam_model_registry_baseline` allows controlled ablation under identical GT-derived box prompts, quantifying HQ-SAM's `+16.9%` IoU gain on `P3M-10K` and speedup from `0.4752s` to `0.1115s`.
- **If unsure:** Say Plain SAM serves as the experimental control / baseline.

**Q9. What is the difference between `third_party/` and `Concurrent_Pipeline/` in your directory?**
- **Beginner:** `third_party/` contains the reference repos that our `src/` code actually imports and runs from. `Concurrent_Pipeline/` holds clean standalone clones of BiRefNet and SAM-HQ kept separately for code showcase/reference without touching the working app.
- **Technical:** `src/pipeline.py` and `src/evaluate.py` prepend `third_party/BiRefNet` and `third_party/sam-hq` to `sys.path` (and `.venv` installs `third_party/sam-hq` editable). `Concurrent_Pipeline/` is completely isolated and unimported at runtime.
- **If unsure:** State clearly which folder is imported (`third_party/`) and which is standalone (`Concurrent_Pipeline/`).

**Q10. Are solar filaments, cell/mitochondria, or railway CCTV already implemented in this project?**
- **Beginner:** No, Sir—to be completely honest, those are target real-world domains that motivate this kind of fine-detail and promptable segmentation, not datasets currently inside the repo. Right now we tested and evaluated on product jewelry, thin structures (`DIS5K`), portraits (`P3M-10K`), salient objects (`DUTS`), camouflaged wildlife (`NC4K`), and a sample video.
- **Technical:** Adapting UFIS to solar H-alpha filaments, electron microscopy mitochondria, or low-light railway CCTV would require domain-specific validation and likely fine-tuning or domain prompts, which we list under future work.
- **If unsure:** State honestly that those three are future application domains, not implemented datasets.

---

### Category C: BiRefNet Questions

**Q11. What does "Bilateral Reference" mean in BiRefNet?**
- **Beginner:** Instead of looking at an image only from coarse to fine, BiRefNet looks at two references together: *what* the main object is globally, and *where* the sharp edge gradients are in high resolution—helping it keep tiny details like hair strands sharp.
- **Technical:** BiRefNet pairs a Localization Module (semantic global context) with a Reconstruction Module that fuses both inward reference (source image & gradient cues at high resolution) and outward reference (multi-scale decoder predictions) across hierarchical decoder stages.
- **If unsure:** Say it combines high-level semantic localization with high-resolution detail/gradient cues during decoding, and avoid inventing exact layer counts you didn't inspect.

**Q12. What does "Dichotomous Image Segmentation (DIS)" mean?**
- **Beginner:** "Dichotomous" simply means splitting an image into two exact parts—ultra-detailed foreground vs. background—on high-resolution images with very complex edges (like fences, cables, or fern leaves).
- **Technical:** DIS is category-agnostic binary segmentation on high-resolution images featuring intricate, slender, or perforated structures (benchmarked on `DIS5K`), requiring fine structural accuracy rather than just coarse object detection.
- **If unsure:** Break down "di-chotomous" = two-part foreground/background separation at high structural detail.

**Q13. Why did you use `BiRefNet_lite` instead of standard `BiRefNet` or `BiRefNet_HR`?**
- **Beginner:** Our laptop GPU has 5.67 GB usable VRAM. Full `BiRefNet` (`swin_v1_large`) and `BiRefNet_HR` (`2048x2048`) need much more memory and run slower, whereas `BiRefNet_lite` (`swin_v1_tiny`, 178 MB) at `768x768` FP16 fits easily within 2.74 GB peak VRAM.
- **Technical:** `RuntimeConfig.auto()` detects `vram_total_gb < 8.0` and selects `ZhengPeng7/BiRefNet_lite` with `768x768` input and `torch.float16` autocast, trading minor ultra-fine resolution for safe VRAM headroom and ~`0.18s` average inference time.
- **If unsure:** Cite the 5.67 GB VRAM constraint and `2.739 GB` measured peak VRAM.

**Q14. What does `refine_foreground` do after BiRefNet predicts a mask?**
- **Beginner:** Around hair or thin edges, pixels are a mix of foreground color and background color (e.g., blue sky bleeding into hair). `refine_foreground` estimates the true foreground color so the transparent PNG cutout doesn't have an ugly colored halo.
- **Technical:** Imported from `third_party/BiRefNet/image_proc.py`, `refine_foreground()` executes a two-pass GPU/CPU **Fast Blur Fusion Foreground Estimator** (`r=90`, then `r=6`) using local mean-blurred alpha and background estimates to reconstruct clean foreground RGB values along semi-transparent boundaries.
- **If unsure:** Explain it removes background color contamination ("color bleeding/halos") along soft edges of the RGBA cutout.

**Q15. Why does BiRefNet sometimes fail completely on camouflaged images (`NC4K` IoU = `0.4112`)?**
- **Beginner:** Because BiRefNet is automatic—it has no prompt telling it *where* to look. When a chameleon or seahorse blends perfectly into leaves or coral, BiRefNet gets fooled by brighter, higher-contrast leaves or coral nearby.
- **Technical:** Unprompted dichotomous/salient models rely on visual contrast and learned objectness priors; in heavy camouflage (`camouflaged_nc4k_09`, `0.000` IoU), distractor foliage exhibits stronger local saliency than the target, causing false-positive localization unless a spatial prompt is supplied.
- **If unsure:** Point directly to our chameleon/seahorse failure cases in `docs/RESULTS.md`.

---

### Category D: HQ-SAM Questions

**Q16. How does HQ-SAM improve upon Meta's original SAM?**
- **Beginner:** Original SAM's mask decoder uses only the final compressed feature map, which loses fine edge details. HQ-SAM adds a learnable "High-Quality Output Token" and mixes in **early** high-resolution features from the encoder, making edges much crisper.
- **Technical:** `MaskDecoderHQ` freezes SAM's ViT image encoder and prompt encoder, introduces a learnable **HQ-Output Token**, and performs **Global-Local Feature Fusion** by combining early ViT block features (fine spatial edges) with final ViT semantic features before predicting high-resolution mask logits.
- **If unsure:** Mention the two key additions: the HQ Output Token and fusing early + final ViT features.

**Q17. What does `Light HQ-SAM (vit_tiny)` mean, and why is it faster than Plain SAM (`vit_b`)?**
- **Beginner:** Plain SAM uses a large Vision Transformer (`vit_b`, 358 MB), whereas Light HQ-SAM replaces the heavy image encoder with `TinyViT` (41 MB). Because the encoder is much smaller, it runs **4.3x faster** (`0.1115s` vs `0.4752s`) while still giving sharper edges.
- **Technical:** `build_sam_vit_t` in `third_party/sam-hq/segment_anything/build_sam.py` uses a lightweight hierarchical `TinyViT` backbone (`embed_dims=[64,128,160,320]`) distilled/trained with `MaskDecoderHQ`, dramatically reducing image-encoding FLOPs and VRAM compared to 12-layer `ViT-B`.
- **If unsure:** Point to checkpoint sizes (`41 MB` vs `358 MB`) and measured inference times (`0.1115s` vs `0.4752s`).

**Q18. What does the `hq_token_only=True` checkbox in Tab 2 mean?**
- **Beginner:** When `hq_token_only=True`, we tell HQ-SAM to use only its specialized High-Quality mask output for a single clear object rather than blending with SAM's multi-mask candidate outputs.
- **Technical:** Passed through `predictor.predict(..., hq_token_only=True)` inside `_run_sam_family()`, this selects the HQ-Output Token prediction path in `MaskDecoderHQ` for crisp single-object masks when unambiguous prompts (like a tight box) are provided.
- **If unsure:** Explain it forces HQ-SAM to use the single high-quality token path for single-object extraction.

**Q19. What types of prompts does our HQ-SAM integration support?**
- **Beginner:** It supports **bounding boxes** (either 2 clicks in the UI or `x1,y1,x2,y2` coordinates), **foreground positive points (`1`)**, **background negative points (`0`)**, or a combination of box + points.
- **Technical:** Both `_run_sam_family()` in `src/pipeline.py` and Tab 2 in `src/app.py` pass `point_coords`, `point_labels` (`1` = fg, `0` = bg), and `box` (`XYXY`) to `SamPredictor.predict()`. If both are omitted, it defaults to a full-image bounding box.
- **If unsure:** List boxes and foreground/background points.

**Q20. Why not use HQ-SAM in automatic mode everywhere and remove BiRefNet?**
- **Beginner:** Without a user prompt, HQ-SAM doesn't know *what* object to segment (our fallback full-image box isn't as accurate as BiRefNet's automatic saliency), and even with a ground-truth box, HQ-SAM got `0.6398` IoU on thin `DIS5K` objects whereas automatic BiRefNet got `0.8000` IoU and `0.9911` IoU on portrait hair.
- **Technical:** Empirically, `BiRefNet_lite` outperforms box-prompted `HQ-SAM` across `portrait_p3m`, `salient_duts`, and `thin_dis5k` (`0.7748` vs `0.7627` overall IoU, `0.0410` vs `0.0677` MAE) without needing any manual box.
- **If unsure:** Cite the `DIS5K` (`0.8000` vs `0.6398` IoU) and `P3M` (`0.9911` vs `0.9602` IoU) results.

---

### Category E: Architecture and Implementation Questions

**Q21. Walk me through how you prevent CUDA Out-Of-Memory errors on a 6 GB GPU.**
- **Beginner:** First, we pick lightweight model variants (`BiRefNet_lite` + `HQ-SAM vit_tiny`). Second, we run BiRefNet in half-precision (`FP16`) at `768x768` with batch size 1. Third, our pipeline keeps only **one** model on the GPU at a time and moves the others to CPU RAM.
- **Technical:** `RuntimeConfig.auto()` adapts when `vram_total_gb < 8.0`, and `SegmentationPipeline._offload_others(keep)` transfers inactive `nn.Module` instances via `.to("cpu")`, runs `gc.collect()`, and calls `torch.cuda.empty_cache()`, capping peak VRAM at `2.739 GB`.
- **If unsure:** Mention lightweight variants, FP16 autocast, `768x768`, and CPU offloading.

**Q22. Why did you choose Gradio instead of Flask/React or Streamlit?**
- **Beginner:** Gradio lets us build a clean 4-tab web interface with image upload, click-coordinate capture (`gr.SelectData`), RGBA transparency previews, and video playback directly in Python without writing separate HTML/JavaScript frontend code.
- **Technical:** `gr.Blocks` in `src/app.py` natively handles NumPy/PIL image serialization, `gr.State` for interactive prompt click state, `gr.Image.select` pixel coordinate callbacks, and `gr.Video` streaming on `127.0.0.1:7860`.
- **If unsure:** State Gradio's native Python support for vision inputs, click events, and fast ML prototyping.

**Q23. How does interactive 2-click bounding-box drawing work in `src/app.py`?**
- **Beginner:** When you click the image twice in Box mode, Gradio sends the `(x, y)` coordinates of each click to our Python handler `_on_prompt_click()`, which computes `[min_x, min_y, max_x, max_y]`, stores it in the box textbox, and draws a green rectangle on the preview image.
- **Technical:** `prompt_raw.select(_on_prompt_click, ...)` reads `evt.index[0], evt.index[1]` from `gr.SelectData`, appends to `gr.State` (`state_clicks`), formats `x1,y1,x2,y2` once `len(clicks) == 2` (resetting on a 3rd click), and updates `prompt_preview` via `_draw_prompt_preview()`.
- **If unsure:** Explain `gr.SelectData` captures click `(x, y)` coordinates and two clicks form `x1,y1,x2,y2`.

**Q24. How does your video pipeline work and why is `libx264` + even dimensions mentioned in `src/video.py`?**
- **Beginner:** It reads the video frame-by-frame with OpenCV, segments each frame with BiRefNet, puts the subject on a green background, and saves an MP4. H.264 video codecs (`libx264`) require width and height to be even numbers, so we trim 1 pixel if a dimension is odd.
- **Technical:** `process_video()` enforces `even_h = h - (h % 2)` and `even_w = w - (w % 2)` for `yuv420p`/`libx264` compatibility, runs `pipe.segment(..., mode="auto", model_name="birefnet")`, composites via `_composite_cutout()`, writes via `imageio.get_writer(..., codec="libx264")` with `cv2.VideoWriter` (`mp4v`) fallback, and computes `avg_fps`.
- **If unsure:** Explain frame-by-frame BiRefNet inference + green-screen compositing + H.264 even-dimension requirement.

**Q25. Wait—didn't you say BiRefNet and HQ-SAM don't automatically cascade, yet `create_comparison_grid()` computes a box from BiRefNet? Explain that.**
- **Beginner:** Good catch, Sir! Inside `create_comparison_grid()`, if the user doesn't draw a box, we compute a bounding box from BiRefNet's mask *only so Plain SAM and HQ-SAM have a box prompt to test on in the comparison grid*. During normal `segment()` inference, BiRefNet and HQ-SAM remain independent selectable modes.
- **Technical:** `_auto_foreground_box(res_biref["mask"], pad=8)` generates a fair comparison prompt for `sam` and `hq_sam` inside `create_comparison_grid()`, whereas `SegmentationPipeline.segment()` dispatches strictly to either `_run_birefnet()` or `_run_sam_family()`.
- **If unsure:** Clarify that `_auto_foreground_box()` is only inside `create_comparison_grid()` for fair benchmarking, not an automatic BiRefNet->HQ-SAM refinement stage.

---

### Category F: Machine Learning & Deep Learning Questions

**Q26. What is a Vision Transformer (ViT) and Swin Transformer, and how do they differ from CNNs?**
- **Beginner:** A CNN slides small local filters (like 3x3 patches) across an image, learning edges first and shapes later. A Vision Transformer splits the image into patches and uses **self-attention** so distant parts of the image can talk to each other immediately. **Swin Transformer** is a hierarchical ViT that uses shifted windows so it stays fast on high-resolution images.
- **Technical:** Standard ViT (`vit_b` in Plain SAM) computes global self-attention over `16x16` patches ($O(N^2)$ in sequence length). Swin Transformer (`swin_v1_tiny` in `BiRefNet_lite`) computes attention inside local shifted windows across multi-scale feature pyramids, reducing complexity to linear in image size while retaining multi-scale resolution.
- **If unsure:** Contrast CNN local convolutions with Transformer self-attention, and note Swin/TinyViT are hierarchical and much lighter on high-res inputs.

**Q27. What is FP16 Mixed Precision (`autocast`), and does it hurt accuracy?**
- **Beginner:** Normally deep learning uses 32-bit numbers (`float32`). FP16 uses 16-bit half-precision numbers during inference—which cuts memory roughly in half and runs faster on NVIDIA Tensor Cores—while keeping sensitive ops safe. On our tasks, accuracy loss is negligible.
- **Technical:** `torch.amp.autocast(device_type="cuda", dtype=torch.float16)` runs convolutions/matmuls in FP16 while keeping reductions/normalizations numerically stable; we then cast `preds` back `.to(torch.float32)` before bilinear interpolation and mask thresholding.
- **If unsure:** State FP16 halves tensor memory and speeds up CUDA inference with negligible accuracy drop.

**Q28. Why do we wrap inference in `with torch.no_grad():` and call `model.eval()`?**
- **Beginner:** During testing/demo we aren't training the model. `torch.no_grad()` stops PyTorch from saving intermediate values needed for backpropagation (which saves huge amounts of VRAM), and `model.eval()` freezes training behaviors like Dropout and BatchNorm updates.
- **Technical:** `model.eval()` switches BatchNorm/Dropout layers to inference mode; `torch.no_grad()` disables autograd graph construction, avoiding storing activations in VRAM during forward passes.
- **If unsure:** `model.eval()` = deterministic inference layers; `no_grad()` = no gradient tracking, lower memory, faster runtime.

**Q29. What is Zero-Shot Segmentation (in SAM / HQ-SAM)?**
- **Beginner:** "Zero-shot" means the model can segment a brand-new object type it was never specifically trained on (like a bronze museum armlet or twisted gold ring), purely from a user's box or point prompt.
- **Technical:** Promptable foundation models trained on SA-1B (1.1B masks) learn class-agnostic "what makes an object" boundaries conditioned on geometric prompts, enabling generalization to unseen categories without task-specific retraining.
- **If unsure:** Explain it means segmenting unseen object categories without retraining, guided by prompts.

**Q30. Why is `batch_size=1` used in `RuntimeConfig`?**
- **Beginner:** Because we segment one uploaded image (or one video frame) at a time interactively, and keeping `batch_size=1` minimizes peak GPU memory on our 6 GB card.
- **Technical:** Larger batches scale activation memory linearly and require uniform resized tensors across inputs; `batch_size=1` guarantees interactive low-latency execution within `< 8 GB` VRAM.
- **If unsure:** Say interactive single-image inference + low VRAM budget make `batch_size=1` optimal.

---

### Category G: Results, Evaluation, and Limitations

**Q31. How was your evaluation dataset constructed, and is the comparison between BiRefNet and HQ-SAM completely fair?**
- **Beginner:** We evaluated 48 labelled images—12 from each of 4 public benchmarks (`DIS5K`, `NC4K`, `P3M-10K`, `DUTS`). Notice an important nuance we honestly report: BiRefNet ran with **zero prompts**, whereas Plain SAM and HQ-SAM were given a **tight bounding box** derived from the ground-truth mask (+4 px).
- **Technical:** Giving SAM/HQ-SAM a GT-derived box (`box_from_gt_mask(gt_arr, pad=4)`) tests their **best-case boundary segmentation** when localization is solved, while testing BiRefNet in **zero-prompt `auto` mode** evaluates both localization and boundary detail—which explains why BiRefNet excels when foreground is clear (`P3M`, `DIS5K`, `DUTS`) but fails on unprompted camouflage (`NC4K`).
- **If unsure:** Always explicitly mention the prompting difference (`auto` vs `GT+4px box`)—professors love this level of scientific honesty!

**Q32. Why do you report S-measure, F-measure, and MAE alongside IoU and Dice?**
- **Beginner:** IoU and Dice first force the soft mask into strict black-and-white (`>= 0.5`), which ignores how good the soft gray edge probabilities are. S-measure, F-measure, and MAE evaluate the **continuous** `[0, 1]` mask directly, and are the standard metrics used in BiRefNet and DIS/COD literature.
- **Technical:** `src/evaluate.py` reuses `SMeasure`, `FMeasure`, and `MAEMeasure` directly from `third_party/BiRefNet/evaluation/metrics.py` to evaluate structural similarity, precision-recall trade-off across 255 thresholds, and continuous pixel error, complemented by binary `IoU` and `Dice` at threshold `0.5`.
- **If unsure:** Explain IoU/Dice test binary overlap at 0.5, while S-measure/F-measure/MAE test continuous mask quality and structure.

**Q33. Your Plain SAM (`vit_b`) actually scored slightly higher IoU (`0.6474`) than HQ-SAM (`0.6118`) on `camouflaged_nc4k`! Why?**
- **Beginner:** Great observation, Sir! Remember we used **Light HQ-SAM (`vit_tiny`)**—a 41 MB compressed encoder—versus **Plain SAM (`vit_b`)** with a 358 MB encoder that is 9x larger and 4x slower. On noisy, low-contrast camouflaged textures, the much heavier `vit_b` encoder extracted slightly richer texture features, whereas Light HQ-SAM still ran 4x faster (`0.124s` vs `0.510s`) and dominated on portraits and thin structures.
- **Technical:** This reflects the backbone capacity trade-off (`TinyViT` vs `ViT-B`) on ambiguous low-contrast camouflage textures; using `sam_hq_vit_b.pth` would combine `ViT-B` encoder capacity with `MaskDecoderHQ`, at higher VRAM/latency cost.
- **If unsure:** Point to `TinyViT` (41 MB) vs `ViT-B` (358 MB) encoder capacity trade-off.

**Q34. What is the biggest limitation of your video pipeline right now?**
- **Beginner:** Every frame is segmented independently like a separate photo, so there is no memory from the previous frame. That causes slight edge flicker on thin moving objects (like bicycle spokes), and running BiRefNet per frame gives `6.25 FPS` rather than real-time `24–30 FPS`.
- **Technical:** `src/video.py` lacks optical-flow warping or memory-attention temporal propagation (as in SAM-2 / XMem), explicitly returning `"temporal_consistency": "not_handled"`.
- **If unsure:** State clearly: independent per-frame inference -> boundary jitter + `6.25 FPS` speed.

**Q35. How did you verify that your code actually works and doesn't break?**
- **Beginner:** We wrote 10 automated tests in `tests/test_ufis.py` covering imports, GPU model loading, mask shapes, non-empty outputs, RGBA alpha matching, box-prompt IoU, CLI execution, 10-frame video MP4 generation, evaluation metrics, and Gradio app building—and all 10 pass in ~16–20 seconds.
- **Technical:** Verified via `make test` (`docs/test_log.txt`: `10 passed in 15.68s`), plus 48-pair quantitative evaluation (`make eval`) and HTTP `200` verification of `src.app`.
- **If unsure:** Mention the 10 passing pytest integration tests in `tests/test_ufis.py`.

---

### Category H: Real-World Applications & Future Scope

**Q36. How would you extend UFIS to handle railway CCTV surveillance for suspicious objects?**
- **Beginner:** CCTV frames are noisy, low-light, and contain many people and trains, so an automatic foreground model alone wouldn't know what is "suspicious." We would add a detector (or operator alert box) to detect unattended bags or objects on tracks and pass those bounding boxes to HQ-SAM (plus temporal tracking across frames) to segment them cleanly.
- **Technical:** Integrate an object/anomaly detector (e.g., GroundingDINO or YOLO) to emit candidate bounding boxes automatically into `SegmentationPipeline.segment(..., mode="box", model_name="hq_sam")` with temporal tracking across video frames.
- **If unsure:** Explain combining an anomaly/object detector for box proposals with HQ-SAM + video temporal tracking.

**Q37. What challenges would arise if applying UFIS directly to cell/mitochondria microscopy or solar filaments without retraining?**
- **Beginner:** Both BiRefNet and SAM were trained mostly on everyday natural photos (people, animals, products). Microscopy images and solar telescope images look very different in texture, contrast, and grayscale intensity—so zero-shot performance could miss subtle organelles or solar loops unless we fine-tune on domain masks.
- **Technical:** Domain shift between natural RGB imagery (`DIS5K`/`SA-1B`) and single-channel/false-color scientific modalities (electron microscopy, H-alpha solar imagery) degrades unprompted saliency priors and requires domain-specific fine-tuning or LoRA/decoder adaptation.
- **If unsure:** Emphasize domain shift from natural photos to scientific/medical imaging and need for domain fine-tuning.

**Q38. How could you make BiRefNet and HQ-SAM work together automatically instead of choosing one tab/mode?**
- **Beginner:** We could build a two-stage cascade: run BiRefNet (or a detector) first to get a rough foreground box or mask, and if confidence is low or multiple objects exist, automatically feed that box/mask into HQ-SAM for targeted refinement.
- **Technical:** Implement an uncertainty/saliency-triggered cascade where coarse proposals (from GroundingDINO or BiRefNet connected-component bounding boxes) automatically prompt `MaskDecoderHQ`—extending the prototype `_auto_foreground_box()` helper already in `src/pipeline.py`.
- **If unsure:** Describe a 2-stage proposal -> HQ-SAM refinement pipeline.

**Q39. How would you make the video pipeline real-time (`20+ FPS`) and flicker-free?**
- **Beginner:** Instead of running the heavy model on every single frame from scratch, we can segment keyframes and propagate masks to intermediate frames using optical flow or a video-memory model like SAM 2, or compile/export the model to ONNX/TensorRT.
- **Technical:** Use TensorRT/ONNX FP16 export for faster per-frame throughput combined with temporal mask propagation (SAM 2 memory bank or optical-flow-guided temporal smoothing) to enforce inter-frame consistency.
- **If unsure:** Suggest TensorRT/ONNX acceleration + temporal propagation / SAM 2.

**Q40. If a user uploads an image on a machine WITHOUT an NVIDIA GPU (CPU-only), will your project crash?**
- **Beginner:** No, Sir! `src/config.py` checks `torch.cuda.is_available()`. If there is no GPU, it automatically switches `device="cpu"` and disables CUDA FP16 `autocast`, so everything still runs—just slower.
- **Technical:** `RuntimeConfig.auto()` sets `device="cpu"`, `use_fp16=False`, and `amp_ctx = nullcontext()` inside `_run_birefnet()`, while `make_cutout_rgba()` passes `device="cpu"` to `refine_foreground()` so its CPU blur-fusion path executes cleanly.
- **If unsure:** Explain `detect_hardware()` falls back cleanly to CPU mode with FP16 disabled.

---

## Phase 9: Last-Minute Revision Sheet

### Project Definition (2 Sentences)
**UFIS (Unified Fine Image Segmentation)** is an integrated Python framework that combines automatic high-resolution segmentation (**BiRefNet**) and promptable high-quality segmentation (**HQ-SAM**, alongside **Plain SAM** as baseline) under one unified API, CLI, video pipeline, and 4-tab Gradio web UI. It is engineered to run smoothly on consumer GPUs with under 8 GB VRAM (`2.739 GB` measured peak on an RTX 3050 6 GB).

### Problem Statement (2 Sentences)
Fine-detail image segmentation—such as hair strands, braided chains, thin wires, and camouflaged targets—is normally split across incompatible task-specific models that either lack spatial control or blur intricate boundaries. Meanwhile, running multiple modern vision transformers on a `< 8 GB` laptop GPU easily causes out-of-memory failures.

### Proposed Solution (2 Sentences)
We unify `BiRefNet_lite` (for zero-click automatic fine-detail cutouts with `refine_foreground` color estimation) and `Light HQ-SAM (vit_tiny)` (for box/point-prompted target isolation) inside a single VRAM-aware pipeline (`FP16`, `768x768`, CPU offloading of inactive models). We validate the system with 10 automated pytest checks and a 48-image quantitative benchmark across `DIS5K`, `NC4K`, `P3M-10K`, and `DUTS`.

### Architecture Flow Diagram
```text
Input Image / MP4 Frame
   │
   ├──► [mode="auto"] ──► BiRefNet_lite (768x768, FP16, CUDA) ──► Bilinear Resize (HxW)
   │                                                                     │
   └──► [mode="prompt" (box/pts)] ──► HQ-SAM (vit_tiny) / Plain SAM ─────┼──► Mask [0,1]
                                                                         │
          (GPU Offloading keeps <= 1 model on VRAM)                      ▼
                                                       Threshold (0.5) + refine_foreground
                                                                         │
                                                                         ▼
                                            Outputs: Mask PNG | RGBA Cutout | Overlay | MP4
```

### Role of Every Major Module
- `src/config.py`: Hardware/VRAM detection (`detect_hardware`) and low-VRAM defaults (`RuntimeConfig.auto()`).
- `src/pipeline.py`: Lazy model loading, GPU->CPU offloading, BiRefNet & SAM/HQ-SAM inference, `refine_foreground` RGBA cutouts, overlays, and 4-panel comparison grids.
- `src/app.py`: 4-tab Gradio Web UI (`Auto segmentation`, `Box-prompt refinement`, `Compare models`, `Video`).
- `src/cli.py`: Command-line single-image runner saving `_mask.png`, `_cutout.png`, `_overlay.png`.
- `src/video.py`: Frame-by-frame BiRefNet MP4 green-screen cutout generator (`6.25 FPS`).
- `src/evaluate.py`: Benchmarks 48 image/GT pairs using S-measure, max F-measure, MAE, IoU, Dice, and time.
- `tests/test_ufis.py`: 10 end-to-end automated unit & integration tests.

### Role of Each Model
- **BiRefNet (`BiRefNet_lite`, 178 MB):** Automatic zero-prompt high-detail cutout specialist (best on portraits `0.9911` IoU, thin structures `0.8000` IoU, products).
- **HQ-SAM (`sam_hq_vit_tiny.pth`, 41 MB):** Promptable precision selector (`box`/`point`) with crisp boundaries; **4.3x faster** than Plain SAM and recovers camouflaged targets (`0.6118` IoU vs `0.4112` unprompted BiRefNet).
- **Plain SAM (`sam_vit_b_01ec64.pth`, 358 MB):** Baseline reference model used to benchmark HQ-SAM's speed and edge-quality gains.

### Important Technologies
PyTorch `2.15.0+cu132` (FP16 `autocast`) · Hugging Face `transformers` · `timm` · `segment-anything` (`sam-hq`) · Gradio `6.33.0` · OpenCV & Pillow · `imageio-ffmpeg` · `pandas` & `pytest`

### Exact Run Command
```bash
cd /home/mikasa/Projects/UFIS/unified-fine-segmentation
.venv/bin/python -m src.app
# Open in browser: http://127.0.0.1:7860
```

### Five Most Important Technical Concepts
1. **Bilateral Reference (`BiRefNet`):** Combines global semantic localization with high-resolution detail/gradient reconstruction.
2. **HQ-Output Token & Global-Local Fusion (`HQ-SAM`):** Injects early fine ViT features + a learnable HQ token into SAM's decoder for sharp edges.
3. **Low-VRAM GPU Offloading (`_offload_others`):** Keeps at most 1 model on VRAM at a time (`2.739 GB` peak on a `5.67 GB` RTX 3050).
4. **Fast Blur-Fusion Foreground Estimation (`refine_foreground`):** Eliminates background color halos along soft alpha cutout edges.
5. **IoU, S-measure, F-measure & MAE:** Complementary binary overlap and continuous structural/pixel error metrics across 48 benchmark pairs.

### Top 10 Most Likely Viva Questions (Quick Recall)
1. *Why use both BiRefNet and HQ-SAM?* -> BiRefNet wins automatic fine detail; HQ-SAM adds prompt control for multi-object isolation & camouflage.
2. *Did you train the models?* -> No, used official pretrained weights; engineered unified pipeline, low-VRAM runtime, 4-tab UI, video & 48-pair eval.
3. *How does it fit in 6 GB VRAM?* -> `BiRefNet_lite`, `768x768`, FP16 `autocast`, `vit_tiny` HQ-SAM, `batch_size=1`, and CPU offloading (`2.74 GB` peak).
4. *Why did BiRefNet fail on NC4K camouflage?* -> Unprompted saliency locks onto brighter leaves/coral; box prompt lets HQ-SAM recover the target.
5. *How much better is HQ-SAM than Plain SAM?* -> `+16.9%` IoU on portraits, `+4.9%` IoU on thin objects, and `4.3x` faster (`0.112s` vs `0.475s`).
6. *What does `refine_foreground` do?* -> Two-pass blur-fusion color estimation removing background halo bleed from RGBA cutouts.
7. *What is the limitation of your video mode?* -> Frame-by-frame only (`6.25 FPS`), no temporal smoothing (`temporal_consistency: not_handled`).
8. *Was the evaluation protocol identical?* -> BiRefNet ran `auto` (unprompted); SAM & HQ-SAM got a GT-derived box (`+4 px` pad)—disclosed transparently.
9. *Are solar/cell/CCTV datasets implemented?* -> No, those are motivated future domains requiring domain-specific fine-tuning/detectors.
10. *Does it work without a GPU?* -> Yes, `detect_hardware()` falls back to `cpu` and disables CUDA FP16 automatically.

### Five Things You Must NEVER Incorrectly Claim
1. **NEVER claim** you trained BiRefNet or HQ-SAM from scratch (they use pretrained author checkpoints).
2. **NEVER claim** BiRefNet automatically feeds masks into HQ-SAM during normal inference (they are separate selectable modes `auto` vs `prompt`; only `create_comparison_grid()` derives a comparison box from BiRefNet when no box is provided).
3. **NEVER claim** solar filament, cell/mitochondria, or railway CCTV datasets/pipelines are implemented in this repo (they are conceptual future domains).
4. **NEVER claim** video segmentation has temporal smoothing or runs in real time (it runs frame-by-frame at `6.25 FPS` with minor flicker).
5. **NEVER claim** SAM and HQ-SAM ran unprompted in the 48-image evaluation (they received GT-derived `+4 px` bounding boxes while BiRefNet ran automatically).
