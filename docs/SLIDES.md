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
- **Limitations:** Per-frame video jitter (no temporal propagation), lite `768x768` trade-off vs `BiRefNet_HR`, no automatic-to-prompt cascade yet.
- **Future Work:** Add optical-flow / SAM-2 temporal propagation for video; auto-propose boxes from saliency/GroundingDINO to HQ-SAM on camouflage.
- **References:** Zheng et al. (BiRefNet, CAAI AIR 2024), Ke et al. (HQ-SAM, NeurIPS 2023), Kirillov et al. (SAM, 2023), DIS5K, NC4K, P3M-10K, DUTS.
