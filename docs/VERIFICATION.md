# Verification Log & Environment Report

## Hardware Environment
Detected on 2026-12-09 via `nvidia-smi`, `lscpu`, `free -h`, and `src.config.detect_hardware()`:
- **OS / Kernel:** `Linux-6.17.9-arch1-1-x86_64-with-glibc2.42`
- **CPU:** 12th Gen Intel(R) Core(TM) i5-12450HX (12 logical CPUs)
- **System RAM:** 15 GiB total (~9.0 GiB available)
- **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`5.67 GiB` usable VRAM reported by PyTorch)
- **NVIDIA Driver / CUDA:** Driver `580.105.08`, CUDA `13.2` (PyTorch `2.15.0+cu132`)

## Software & Pinned Versions
- **Python:** `3.11.13` (`.venv` created with `uv`)
- **Core Packages (`requirements.txt`):**
  - `torch==2.15.0` (`2.15.0+cu132`), `torchvision==0.29.2`
  - `transformers==5.27.0`, `huggingface-hub==2.6.0`, `accelerate==1.16.0`, `timm==1.0.32`
  - `numpy==1.26.4`, `opencv-python==4.11.0.86`, `scipy==1.17.1`, `scikit-image==0.26.0`, `kornia==0.9.2`, `einops==0.8.2`
  - `gradio==6.33.0`, `pillow==13.0.0`, `imageio==2.38.2`, `imageio-ffmpeg==0.8.2`
  - `pandas==3.0.6`, `pytest==9.2.0`, `pycocotools==2.0.11`
- **Editable third-party package:** `segment-anything==1.0` installed from `third_party/sam-hq` (unmodified; `git diff` empty across all three `third_party/` repos).

## Low-VRAM (< 8 GB) Adaptations
Because the RTX 3050 Laptop GPU has **5.67 GB VRAM (< 8 GB)**:
1. **Model selection:** Used `ZhengPeng7/BiRefNet_lite` (`swin_v1_tiny`, 178 MB) for BiRefNet and `sam_hq_vit_tiny.pth` (Light HQ-SAM, 41 MB) for HQ-SAM, plus `sam_vit_b_01ec64.pth` (358 MB) as the plain SAM baseline.
2. **Precision & batching:** Enabled `torch.amp.autocast(device_type='cuda', dtype=torch.float16)` for BiRefNet inference and enforced `batch_size=1`.
3. **Resolution:** Set default BiRefNet input resolution to `768x768` (resized back to original `HxW` on output).
4. **Model offloading:** `SegmentationPipeline._offload_others()` keeps only the active model on GPU and moves inactive models to CPU (`torch.cuda.empty_cache()`).
5. **Measured peak VRAM:** `2.739 GB` allocated during multi-model inference (`BiRefNet_lite` + `HQ-SAM` + `Plain SAM` smoke test).

## Exact Commands Run & Observed Results

### 1. Automated Test Suite (`make test`)
Command:
```bash
make test
# runs: bash -o pipefail -c '.venv/bin/python -m pytest -v -s tests/ 2>&1 | tee docs/test_log.txt'
```
Result: **`10 passed, 7 warnings in 19.93s`** (full log saved in `docs/test_log.txt`).
- `test_imports`: PASSED
- `test_model_load`: PASSED (`Device=cuda`, `birefnet`: `0.698s`, `hq_sam`: `0.394s`)
- `test_inference_shape`: PASSED
- `test_not_degenerate`: PASSED
- `test_cutout`: PASSED
- `test_box_prompt`: PASSED
- `test_cli`: PASSED
- `test_video`: PASSED (10-frame clip produced playable MP4 verified with `cv2.VideoCapture`)
- `test_eval_metrics`: PASSED
- `test_app_smoke`: PASSED

### 2. Quantitative Evaluation (`make eval`)
Command:
```bash
.venv/bin/python -m src.evaluate --eval-dir data/eval --out-dir outputs
```
Result: Evaluated **48 image/GT-mask pairs** (12 each from `DIS5K-VD`, `NC4K`, `P3M-500-NP`, `DUTS-TE`) across 3 models (144 inferences total) in `1m 20s`. Outputs saved to `outputs/eval_per_image.csv`, `outputs/eval_summary.csv`, and `outputs/eval_summary.md`.

### 3. Video Processing
Command (`src.video.process_video`):
- Input: `data/samples/video/sample_clip.mp4` (`120` frames, `6.0s` at `20.0 FPS`)
- Output: `outputs/video/sample_clip_cutout.mp4`
- Measured inference time: `19.186s` (`6.25 FPS` average inference rate on RTX 3050 6 GB).

### 4. Gradio Demo Smoke Check
Command:
```bash
.venv/bin/python -m src.app
```
Verified HTTP `200` response at `http://127.0.0.1:7860/`.

## Fallbacks, Skips, and Notes
- **Evaluation dataset subset:** Instead of downloading multi-GB full Google Drive archives for DIS5K/COD/P3M-10K/DUTS, 48 labelled pairs (12 per task) were fetched from the official benchmark splits mirrored on Hugging Face (`nobg/DIS5K`, `nobg/NC4K`, `nobg/P3M-10K`, `nobg/DUTS`).
- **Gradio sharing:** Gradio was verified on `http://127.0.0.1:7860` (`share=False`); public tunnel links are not enabled by default.
- **Temporal consistency:** Video segmentation in the original baseline runs independent per-frame inference; temporal propagation is now provided in the new text-prompted pipeline below.
- **Third-party patches:** None required (`docs/patches/` is empty).

---

## Text-Prompted Video Segmentation Verification (Grounding DINO + SAM 2.1)

- **Environment Versions:** Python `3.11.13`, PyTorch `2.15.0+cu132`, CUDA `13.2`, `transformers 5.27.0`, `sam-2 1.0`, `hydra-core 1.3.8`, `gradio 6.33.0`, GPU `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`5.67 GB` VRAM).
- **Third-Party Pins (`third_party/`):** `Grounded-SAM-2` (`b7a9c29f`), `GroundingDINO` (`856dde20`), `sam2` (`2b90b9f5`, editable install with `SAM2_BUILD_CUDA=0`; benign fallback warning when skipping optional `_C` hole-filling kernel).
- **Optional SAM 3 Backend:** Skipped due to gated weights (custom SAM License) and local 6 GB VRAM / disk constraints.

### Verified Commands & Results

1. **Test Suite (`make test`):**
   ```bash
   make test
   ```
   Observed **`16 passed, 13 warnings in 40.27s`** logged in [docs/test_log.txt](test_log.txt), covering all 9 core image/baseline tests plus `test_app_smoke` (5-tab Gradio verification), `test_prompt_parser`, `test_grounding_cat`, `test_text_video_10_frames`, `test_text_video_id_continuity`, `test_text_video_no_detection`, and `test_cli_video_text_and_ffprobe` (`ffprobe` confirms `nb_frames=10`).
2. **Video Benchmark (`make eval-text-video`):**
   ```bash
   make eval-text-video
   ```
   Completed cleanly (14m14s total across 9 sample runs, 3 BiRefNet baselines, 6 DAVIS val sequences, 3 refine ablations, and 4 failure cases), writing `outputs/text_video_eval/video_eval_summary.md`, CSVs, and contact sheets.
3. **End-to-End CLI Demo (`make demo-text-video`):**
   ```bash
   make demo-text-video
   ```
   Generates `overlay.mp4`, `cutout.mp4`, `masks/*.png`, `masks.zip`, and `result.json` in `outputs/text_video/demo_run/`.
4. **5-Tab Gradio App Smoke Check (`python -m src.app`):**
   Verified HTTP `200` launch response and 5 tabs including `Text-prompt video` and `Video (no prompt, baseline)`.
