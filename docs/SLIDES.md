# 10-Slide Presentation Outline: Unified Fine Image Segmentation

## Slide 1 — Problem Statement & Motivation
- Fine-detail segmentation (hair, chains, fences, camouflaged wildlife) is typically fragmented across separate task-specific models.
- Goal: Evaluate whether one unified framework can handle **salient-object**, **camouflaged**, **thin-structure (DIS)**, and **matting-style** tasks, with optional **box/point prompt refinement**.

## Slide 2 — Six Target Use Cases
1. Product background removal (`product_00..03`: twisted gold chains, watch movement)
2. Thin-structure objects (`thin_00..03`: bicycle spokes, chain-link fence, fern fronds)
3. Camouflaged wildlife (`camouflaged_00..02`, `NC4K`)
4. Portrait / hair matting (`portrait_01..02`: windblown hair, glasses)
5. Video segmentation (`sample_clip.mp4`, 120 frames at 20 FPS)
6. Interactive box/point refinement (isolated single-object selection)

## Slide 3 — Integrated Open-Source Architecture
- **Automatic branch:** `ZhengPeng7/BiRefNet_lite` (`BiRefNet` repo) via Hugging Face `transformers` + `refine_foreground`.
- **Promptable branch:** `SysCV/sam-hq` (`Light HQ-SAM`, `vit_tiny`) and `facebookresearch/segment-anything` (`Plain SAM`, `vit_b`) baseline.
- Clean glue API (`src/pipeline.py`: `segment(image_path, mode, box)` -> mask, binary mask, RGBA cutout, overlay).

## Slide 4 — Hardware Constraints & Low-VRAM Engineering
- Target hardware: **NVIDIA RTX 3050 Laptop GPU (5.67 GB VRAM < 8 GB)**, 15 GiB RAM.
- Optimizations applied: `BiRefNet_lite` (`swin_v1_tiny`, 178 MB), `768x768` input, `torch.float16` autocast, `batch_size=1`, Light HQ-SAM (`vit_tiny`, 41 MB), and CPU offloading of inactive models.
- Measured peak allocated VRAM: **2.739 GB** (fits comfortably with >2.9 GB headroom).

## Slide 5 — Evaluation Protocol & Benchmark Dataset
- **48 labelled pairs** (12 per task) from official public test/validation splits: `DIS5K (DIS_VD)`, `NC4K`, `P3M-10K (P3M_500_NP)`, and `DUTS (test)`.
- **Metrics:** Official BiRefNet `S-measure`, `max F-measure`, `MAE`, plus `IoU` and `Dice`.
- **Protocol:** BiRefNet runs fully automatically; Plain SAM and HQ-SAM receive tight GT-derived bounding boxes (`+4 px` pad).

## Slide 6 — Quantitative Results Across All 4 Tasks
- **Overall (48 pairs):** BiRefNet `0.8659` S-measure / `0.0410` MAE / `0.7748` IoU; HQ-SAM `0.8591` / `0.0677` / `0.7627`; Plain SAM `0.8187` / `0.1175` / `0.7034`.
- **High-detail automatic tasks:** BiRefNet dominates `P3M-10K` (`0.9911` IoU), `DUTS` (`0.8972` IoU), and `DIS5K` (`0.8000` IoU vs `0.6398` HQ-SAM).
- **HQ-SAM vs Plain SAM:** HQ-SAM beats Plain SAM by `+16.9%` IoU on portraits and `+4.9%` IoU on thin structures at **4.3x faster speed** (`0.112s` vs `0.475s`).

## Slide 7 — Qualitative Comparisons (Plain SAM vs HQ-SAM vs BiRefNet)
- Show `compare_portrait_hair.png` (BiRefNet captures individual windblown hair strands where Plain SAM blurs and HQ-SAM clips tips).
- Show `compare_product.png` (clean separation of twisted gold neckrings and interior gaps in `0.15s`).

## Slide 8 — Interactive Demo & Video Pipeline
- 4-tab Gradio Web UI (`python -m src.app`): Auto | Box-prompt refinement | Compare models | Video.
- Targeted box-prompt demo (`interactive_product_left_overlay.png`) selects a single bracelet cleanly.
- Video pipeline (`src/video.py`): 120 frames processed in `19.19s` (**6.25 FPS**) on RTX 3050; documents lack of temporal smoothing.

## Slide 9 — Failure Cases & Root Causes
- **Camouflaged wildlife without prompts (`NC4K` IoU `0.4112`):** `camouflaged_nc4k_09` (chameleon, `0.000` IoU) and `camouflaged_nc4k_07` (pygmy seahorse, `0.000` IoU) — BiRefNet locks onto salient leaves/coral; HQ-SAM with a box prompt recovers the target (`0.6118` avg IoU).
- **Low-contrast foreground (`thin_dis5k_02`, IoU `0.147`):** Cream canvas tote blends into cream curtain; BiRefNet segments only dark straps.

## Slide 10 — Limitations, Future Work & References
- **Limitations:** Image-only cascade not automatic, `768x768` lite backbone trade-off vs `BiRefNet_HR`, phrase grounding lacks relational/counting logic and struggles under dense occlusion (`bmx-trees`, `police_crowd`).
- **Future Work:** Add larger SAM 2.1 / SAM 3 backends when >12 GB VRAM is available; add VLM-backed relational filtering behind `--parser llm`.
- **References:** Zheng et al. (BiRefNet, CAAI AIR 2024), Ke et al. (HQ-SAM, NeurIPS 2023), Kirillov et al. (SAM, 2023), Liu et al. (Grounding DINO, 2023), Ravi et al. (SAM 2, 2024), Ren et al. (Grounded-SAM-2, 2024), DAVIS 2017, DIS5K, NC4K, P3M-10K, DUTS.

## Slide 11 — Text-Prompted Video Segmentation Pipeline
- **Goal:** Replace fixed frame-by-frame video with natural-language prompting (`"horse"`, `"boy, bicycle, and helmet"`) and persistent object IDs (`Text-prompt video` tab + `video-text` CLI; old pipeline preserved as `Video (no prompt, baseline)`).
- **Architecture:** `prompt_parser.py` -> `grounding.py` (`IDEA-Research/grounding-dino-tiny` every `N` frames) -> NMS + mask/box IoU continuous-ID matching -> `SAM 2.1` (`sam2.1_hiera_tiny`) backward & forward propagation with chunking & CPU offload -> `overlay.mp4`, `cutout.mp4`, `masks.zip`, `result.json`.
- **Optional Edge Refinement (`--refine`):** Crop-wise `hqsam` (+0.0252 `ftf_IoU`, 2.31 FPS) or `birefnet` (-0.1921 `ftf_IoU`, 1.77 FPS) vs default `none` (3.93 FPS on 60f `sample_clip`).

## Slide 12 — Text-Prompted Video Results (RTX 3050 6 GB)
- **DAVIS 2017 Val Subset (6 sequences, zero-shot prompts):** Mean **`J = 0.8641`**, Mean **`F = 0.9164`**, Mean **`J&F = 0.8903`** (`dog 0.9745`, `blackswan 0.9728`, `cows 0.9506`, `camel 0.8524`, `bmx-trees 0.8061`, `car-roundabout 0.7853`) at `2.22–2.24 GB` peak VRAM.
- **Temporal Stability vs BiRefNet Baseline:** Higher stability on multi-object and selective scenes (`0.8244` vs `0.7765` on `sample_clip.mp4`; `0.8413` vs `0.5918` isolating `"the moving car"` on `street_traffic_clip.mp4`).
- **Known Failure Modes Documented:** Relational prompts (`"left of"`), dense look-alike crowds (`police_crowd`), high detection thresholds dropping occluded people, and heavy tree-trunk occlusion (`bmx-trees`).
