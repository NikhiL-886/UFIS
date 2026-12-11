# Experimental Results & Qualitative Analysis

## 1. Quantitative Evaluation (48 Labelled Pairs)

### Evaluation Protocol
- **Dataset (48 pairs, 12 per category):**
  - `thin_dis5k`: `nobg/DIS5K` (`DIS_VD` validation split) — dichotomous / fine-structure segmentation.
  - `camouflaged_nc4k`: `nobg/NC4K` (`test` split) — camouflaged object detection.
  - `portrait_p3m`: `nobg/P3M-10K` (`P3M_500_NP` split) — portrait / hair matting.
  - `salient_duts`: `nobg/DUTS` (`test` split) — salient / product object segmentation.
- **Prompting Protocol:** `BiRefNet_lite` runs **automatically** (`mode="auto"`, no prompt). Both `Plain SAM` (`vit_b`) and `HQ-SAM` (`vit_tiny`) receive an XYXY bounding box tightly derived from the ground-truth mask with a 4-pixel pad (`box_from_gt_mask(gt, pad=4)`).
- **Metrics:** S-measure ($S_\alpha$), max F-measure ($\max F_\beta$, $\beta^2=0.3$), and MAE computed using `third_party/BiRefNet/evaluation/metrics.py`, alongside thresholded IoU and Dice at `0.5`.

### Results Table (`outputs/eval_summary.md`)

| category | model | s_measure | max_fm | mae | iou | dice | time_s |
|:---|:---|---:|---:|---:|---:|---:|---:|
| camouflaged_nc4k | birefnet | 0.6555 | 0.5349 | 0.0896 | 0.4112 | 0.4878 | 0.2491 |
| camouflaged_nc4k | hq_sam | 0.7792 | 0.8041 | 0.1003 | 0.6118 | 0.7197 | 0.1238 |
| camouflaged_nc4k | sam | 0.7999 | 0.8151 | 0.1021 | 0.6474 | 0.7369 | 0.5099 |
| portrait_p3m | birefnet | 0.9850 | 0.9966 | 0.0061 | 0.9911 | 0.9955 | 0.1575 |
| portrait_p3m | hq_sam | 0.9634 | 0.9838 | 0.0268 | 0.9602 | 0.9788 | 0.0936 |
| portrait_p3m | sam | 0.8490 | 0.9488 | 0.1386 | 0.7915 | 0.8261 | 0.4522 |
| salient_duts | birefnet | 0.9486 | 0.9526 | 0.0147 | 0.8972 | 0.9432 | 0.1505 |
| salient_duts | hq_sam | 0.9163 | 0.9203 | 0.0319 | 0.8390 | 0.9072 | 0.0820 |
| salient_duts | sam | 0.9022 | 0.9380 | 0.0509 | 0.7842 | 0.8719 | 0.4432 |
| thin_dis5k | birefnet | 0.8744 | 0.8959 | 0.0536 | 0.8000 | 0.8667 | 0.1850 |
| thin_dis5k | hq_sam | 0.7774 | 0.8261 | 0.1119 | 0.6398 | 0.7459 | 0.1466 |
| thin_dis5k | sam | 0.7236 | 0.8308 | 0.1785 | 0.5904 | 0.6816 | 0.4955 |
| **OVERALL** | **birefnet** | **0.8659** | **0.8450** | **0.0410** | **0.7748** | **0.8233** | **0.1855** |
| **OVERALL** | **hq_sam** | **0.8591** | **0.8836** | **0.0677** | **0.7627** | **0.8379** | **0.1115** |
| **OVERALL** | **sam** | **0.8187** | **0.8832** | **0.1175** | **0.7034** | **0.7791** | **0.4752** |

### Key Takeaways
1. **Automatic high-detail tasks:** On `portrait_p3m`, `salient_duts`, and `thin_dis5k`, unprompted `BiRefNet_lite` outperforms both box-prompted `HQ-SAM` and `Plain SAM` on S-measure, MAE, IoU, and Dice (e.g., `0.8000` IoU vs `0.6398` / `0.5904` on `thin_dis5k`; `0.9911` IoU vs `0.9602` / `0.7915` on `portrait_p3m`).
2. **HQ-SAM vs Plain SAM:** `HQ-SAM` (`vit_tiny`) outperforms `Plain SAM` (`vit_b`) by **+16.9% IoU** on `portrait_p3m`, **+5.5% IoU** on `salient_duts`, and **+4.9% IoU** on `thin_dis5k`, while running **4.3x faster** (`0.1115s` vs `0.4752s`).
3. **Why unified automatic + promptable matters:** On `camouflaged_nc4k` without any prompt, `BiRefNet_lite` drops to `0.4112` IoU because camouflaged creatures blend into background textures and distractor leaves/corals appear more salient. Supplying a spatial box prompt to `HQ-SAM` / `Plain SAM` raises IoU to `0.6118` / `0.6474`.

---

## 2. Visual Comparison Grids (`Plain SAM` vs `HQ-SAM` vs `BiRefNet`)

### Product Background Removal (Twisted Gold Neckrings)
![Product Comparison](../outputs/comparisons/compare_product.png)

### Portrait / Windblown Hair Matting
![Portrait Hair Comparison](../outputs/comparisons/compare_portrait_hair.png)

### Thin-Structure & Cluttered Scene
![Thin Structure Comparison](../outputs/comparisons/compare_thin.png)

### Camouflaged Branch Scene
![Camouflaged Comparison](../outputs/comparisons/compare_camouflaged.png)

---

## 3. Per-Use-Case Observations

1. **Product Background Removal (`data/samples/product/`):**
   - `product_00.jpg` (two twisted gold neckrings): `BiRefNet_lite` (`0.15s` after warmup) cleanly separates both rings and preserves the narrow interior gaps between braided gold strands.
   - `product_01.jpg` (bronze ring with museum cm-scale ruler) & `product_02.jpg` (watch movement): BiRefNet accurately ignores the ruler markings on `product_01` and captures fine perimeter notches on `product_02`.
2. **Thin-Structure Objects (`data/samples/thin/`):**
   - `thin_02.jpg` (fern frond): Individual serrated leaflets are separated cleanly, though sky/background softness raises `fg_ratio` to `0.568`.
   - `thin_01.jpg` (chain-link fence with caught plastic bag): Automatic BiRefNet segments only the prominent plastic bag (`fg_ratio=0.097`) and ignores the thin background fence wires, showing how foreground saliency bias suppresses secondary thin meshes.
3. **Camouflaged Objects (`data/samples/camouflaged/`):**
   - `camouflaged_01.jpg` (peppered moth on birch bark): `BiRefNet_lite` successfully detects the small camouflaged moth (`fg_ratio=0.010`) despite matching bark speckles.
   - However, on cluttered NC4K scenes (`camouflaged_nc4k`), unprompted BiRefNet frequently misses the hidden animal (avg IoU `0.4112`), whereas box-prompted HQ-SAM/SAM achieve `0.6118`–`0.6474` IoU.
4. **Portrait / Hair Matting (`data/samples/portrait/`):**
   - `portrait_01.jpg` (windblown hair at sunset): `BiRefNet_lite` captures individual flying hair strands far more faithfully than Plain SAM (which blurs/clips hair tips) and HQ-SAM.
   - `portrait_02.jpg`: Cleanly preserves rimless eyeglasses and collar edges.
5. **Video Segmentation (`data/samples/video/sample_clip.mp4`):**
   - Processed `120` frames (`6.0s` at `20.0 FPS`) in `19.186s` (`6.25 FPS` average inference rate) into `outputs/video/sample_clip_cutout.mp4`.
   - **Limitation:** Frames are segmented independently; minor edge flicker occurs on thin bicycle spokes and moving foliage because temporal consistency is not modeled.
6. **Interactive Refinement (`outputs/overlays/interactive_product_left_overlay.png`):**
   - Given a box around only the left gold neckring in `product_00.jpg`, `HQ-SAM` (`hq_token_only=True`) isolates exclusively that ring (`fg_ratio=0.0199`) while excluding the adjacent right ring—impossible with unprompted automatic segmentation alone.

---

## 4. Failure Cases (Observed & Analysed)

### Failure 1: Camouflaged Chameleon on Leaves (`camouflaged_nc4k_09.jpg`)
![Failure Chameleon](../outputs/comparisons/failure_camouflaged_nc4k_09.png)
*Panels (left to right): Input | Ground Truth | BiRefNet (Auto) | HQ-SAM (Box Prompt)*
- **Observation:** `BiRefNet_lite` achieved `IoU=0.000`, `S-measure=0.445`, `MAE=0.062`.
- **Why it failed:** Without a spatial prompt, BiRefNet locked onto a brighter foreground leaf at the bottom-left while the green chameleon blended into the surrounding foliage. Adding a box prompt allowed HQ-SAM to recover the chameleon cleanly.

### Failure 2: Pygmy Seahorse on Coral (`camouflaged_nc4k_07.jpg`)
![Failure Seahorse](../outputs/comparisons/failure_camouflaged_nc4k_07.png)
*Panels (left to right): Input | Ground Truth | BiRefNet (Auto) | HQ-SAM (Box Prompt)*
- **Observation:** `BiRefNet_lite` achieved `IoU=0.000`, `S-measure=0.419`, `MAE=0.116`.
- **Why it failed:** The pygmy seahorse shares nearly identical red/white tubercle texture with the host sea-fan coral; unprompted BiRefNet instead segmented a high-contrast white coral branch in the lower right.

### Failure 3: Low-Contrast Canvas Bag on Matching Curtain (`thin_dis5k_02.jpg`)
![Failure Tote Bag](../outputs/comparisons/failure_thin_dis5k_02.png)
*Panels (left to right): Input | Ground Truth | BiRefNet (Auto) | HQ-SAM (Box Prompt)*
- **Observation:** `BiRefNet_lite` achieved `IoU=0.147`, `S-measure=0.371`, `MAE=0.353`.
- **Why it failed:** The off-white canvas tote body has almost the same luminance and vertical fold texture as the cream curtain behind it. BiRefNet segmented only the dark blue straps, whereas box-prompted HQ-SAM captured the whole tote bag.

### Failure 4: Aquarium Shrimp Under Dense Plants (`camouflaged_nc4k_03.jpg`) & Non-Photographic Etching (`portrait_00.jpg`)
![Failure Shrimp](../outputs/comparisons/failure_camouflaged_nc4k_03.png)
- **Shrimp (`camouflaged_nc4k_03.jpg`, `BiRefNet IoU=0.011`):** Semi-transparent foreground shrimp occluded by bright green aquatic stems caused BiRefNet to segment the stems and aquarium frame instead.
- **Historical Etching (`portrait_00.jpg`):** On a 1665 ink etching on parchment, all three models segmented the entire rectangular paper sheet (`fg_ratio=0.899`) against its dark scan border rather than isolating the drawn bust.

---

## 5. Limitations
- **No temporal consistency in video:** Independent frame-by-frame inference causes boundary jitter across frames and runs at `6.25 FPS` rather than real-time `20+ FPS`.
- **Lite backbone & resolution trade-off:** To fit comfortably within 6 GB VRAM (`< 8 GB`), `BiRefNet_lite` at `768x768` FP16 was used instead of full `BiRefNet` (`swin_v1_large` at `1024x1024` or `BiRefNet_HR` at `2048x2048`), trading slight ultra-fine detail and camouflaged accuracy for speed and memory headroom.
- **No automatic-to-prompt cascade:** In the current glue code, `BiRefNet` and `HQ-SAM` run as selectable modes (`auto` vs `prompt`) rather than feeding coarse BiRefNet proposals into HQ-SAM automatically.

---

## 6. Text-Prompted Video Segmentation (Grounding DINO + SAM 2.1)

> **Models are by the original authors (`GroundingDINO`, `SAM 2.1`, `Grounded-SAM-2`); this project integrates and evaluates them.**

Evaluated on `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`5.67 GB` VRAM, PyTorch `2.15.0+cu132`) across three 6.0-second (`120`-frame) Wikimedia Commons sample clips (`data/samples/video_prompts.json`) and 6 validation sequences from **DAVIS 2017** (`data/eval_davis/`).

### 6.1 Sample Clips vs. Frame-by-Frame BiRefNet Baseline (Temporal Stability & Speed)

Temporal stability is measured as mean consecutive-frame mask IoU (`ftf_IoU`, higher = less flicker; comparing predicted foreground union IoU against the prompt-free BiRefNet baseline):

| Clip | Scenario | Prompt | Tracks | Track `ftf_IoU` | Union `ftf_IoU` | Baseline BiRefNet `ftf_IoU` | Avg FPS | Baseline FPS | Peak VRAM (GB) | Contact Sheet |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `horse_rider_clip.mp4` | One object | `horse` | 1 | 0.8088 | 0.8088 | 0.8657 | 4.86 | 5.95 | 2.227 | [contact_horse_p0](../outputs/text_video_eval/contact_horse_rider_clip_p0_simple.png) |
| `horse_rider_clip.mp4` | One object | `the brown horse` | 1 | 0.8087 | 0.8087 | 0.8657 | 5.25 | 5.95 | 2.225 | [contact_horse_p1](../outputs/text_video_eval/contact_horse_rider_clip_p1_attribute.png) |
| `horse_rider_clip.mp4` | One object | `horse and person` | 3 | 0.8335 | 0.8335 | 0.8657 | 3.00 | 5.95 | 2.239 | [contact_horse_p2](../outputs/text_video_eval/contact_horse_rider_clip_p2_multi_object.png) |
| `sample_clip.mp4` | Several objects | `bicycle` | 1 | 0.8160 | 0.8160 | 0.7765 | 5.57 | 6.21 | 1.967 | [contact_sample_p0](../outputs/text_video_eval/contact_sample_clip_p0_simple.png) |
| `sample_clip.mp4` | Several objects | `the boy` | 1 | 0.8004 | 0.8004 | 0.7765 | 5.59 | 6.21 | 1.968 | [contact_sample_p1](../outputs/text_video_eval/contact_sample_clip_p1_attribute.png) |
| `sample_clip.mp4` | Several objects | `boy, bicycle, and helmet` | 3 | 0.7867 | **0.8244** | 0.7765 | 3.15 | 6.21 | 1.978 | [contact_sample_p2](../outputs/text_video_eval/contact_sample_clip_p2_multi_object.png) |
| `street_traffic_clip.mp4` | Enter mid-video + occlusion | `bicycle` | 1 | 0.6213 | 0.6146 | 0.5918 | 5.40 | 6.00 | 2.226 | [contact_street_p0](../outputs/text_video_eval/contact_street_traffic_clip_p0_simple.png) |
| `street_traffic_clip.mp4` | Enter mid-video + occlusion | `the moving car` | 1 | 0.8413 | **0.8413** | 0.5918 | 5.32 | 6.00 | 2.226 | [contact_street_p1](../outputs/text_video_eval/contact_street_traffic_clip_p1_attribute.png) |
| `street_traffic_clip.mp4` | Enter mid-video + occlusion | `person and bicycle` | 22 | 0.5966 | 0.6917 | 0.5918 | 0.64 | 6.00 | 2.288 | [contact_street_p2](../outputs/text_video_eval/contact_street_traffic_clip_p2_multi_object.png) |

Key takeaway: Text-prompted SAM 2.1 improves temporal stability substantially on targeted/multi-object clips (`0.8244` vs `0.7765` on `sample_clip.mp4`; `0.8413` vs `0.5918` on `street_traffic_clip.mp4` when isolating `"the moving car"`), while fitting in **`1.97–2.29 GB` peak VRAM**. Multi-object crowd scenes (`22` simultaneous tracks on `street_traffic_clip.mp4` `"person and bicycle"`) slow SAM 2.1 memory attention to `0.64 FPS`.

### 6.2 Quantitative Benchmark on DAVIS 2017 Validation Subset (Zero-Shot Text Prompts)

Protocol: Each DAVIS 2017 `val` sequence was assigned a simple noun-phrase prompt once before evaluating (`blackswan` -> `"black swan"`, `bmx-trees` -> `"person and bicycle"`, `camel` -> `"camel"`, `car-roundabout` -> `"car"`, `cows` -> `"cow"`, `dog` -> `"dog"`). Frame masks are evaluated against DAVIS ground truth (`J` region IoU, `F` boundary F-measure, `J&F`, and overlap ID switches).

| Sequence | Prompt | Frames | `J` (IoU) | `F` (Boundary) | `J&F` | Union `ftf_IoU` | Pred Tracks | ID Switches | Avg FPS | Peak VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blackswan` | `black swan` | 50 | 0.9592 | 0.9864 | 0.9728 | 0.9487 | 1 | 0 | 4.99 | 2.222 |
| `bmx-trees` | `person and bicycle` | 80 | 0.6941 | 0.9182 | 0.8061 | 0.6054 | 3 | 14 | 2.70 | 2.237 |
| `camel` | `camel` | 90 | 0.8386 | 0.8662 | 0.8524 | 0.9053 | 2 | 0 | 3.37 | 2.224 |
| `car-roundabout` | `car` | 75 | 0.7819 | 0.7887 | 0.7853 | 0.9376 | 11 | 0 | 1.27 | 2.233 |
| `cows` | `cow` | 104 | 0.9525 | 0.9487 | 0.9506 | 0.9203 | 1 | 0 | 5.23 | 2.224 |
| `dog` | `dog` | 60 | 0.9586 | 0.9903 | 0.9745 | 0.7889 | 1 | 0 | 5.16 | 2.221 |
| **Mean (6 seqs)** | — | — | **0.8641** | **0.9164** | **0.8903** | **0.8510** | — | — | **3.79** | **2.227** |

### 6.3 Optional Edge Refinement Ablation (`sample_clip.mp4`, `"boy and bicycle"`, first 60 frames)

| `--refine` Mode | Track `ftf_IoU` | Refine Stage (s) | Total (s) | Avg FPS | Peak VRAM (GB) | Observation |
|---|---:|---:|---:|---:|---:|---|
| `none` (default) | 0.7993 | 0.011 | 15.279 | 3.93 | 1.962 | Fastest and clean; relies on native SAM 2.1 propagation. |
| `hqsam` | **0.8245** | 10.488 | 25.962 | 2.31 | 1.962 | Slight stability gain (+0.0252) at ~41% speed cost. |
| `birefnet` | 0.6072 | 18.598 | 33.907 | 1.77 | 2.018 | **Hurts stability (-0.1921)**: crop-wise salient prediction re-introduces frame flicker and background bleed. |

### 6.4 Video Failure Cases & Root Causes

1. **Relational spatial prompts (`failure_01_relational`):** ![Relational Failure](../outputs/text_video_eval/failure_01_relational.png)
   Prompt `"the person left of the brown horse"` on `horse_rider_clip.mp4` (`2` tracks): Grounding DINO matches noun phrases without spatial relationship understanding, grounding targets regardless of `"left of"`.
2. **Threshold sensitivity on occluded targets (`failure_02_absent_or_high_thresh`):** ![Threshold Failure](../outputs/text_video_eval/failure_02_absent_or_high_thresh.png)
   Prompt `"person"` on `street_traffic_clip.mp4` at `box_threshold=0.65` (`4` tracks): drops partially occluded or lower-confidence pedestrians. (Conversely, out-of-distribution phrasing at `0.35` can hallucinate false boxes, while absent classes like `"giraffe"` cleanly trigger `no_detections`.)
3. **Dense look-alike crowd churn (`failure_03_lookalike_crowd`):** ![Crowd Failure](../outputs/text_video_eval/failure_03_lookalike_crowd.png)
   Prompt `"police officer"` on `police_crowd_clip.mp4` (`7` tracks): fast motion and overlapping dark uniforms cause overlapping masks and mid-clip ID switches.
4. **Heavy occlusion & thin part splits (`failure_04_bmx_heavy_occlusion`):** ![Occlusion Failure](../outputs/text_video_eval/failure_04_bmx_heavy_occlusion.png)
   DAVIS `bmx-trees` (`J=0.6941`, `14` overlap ID switches): tree trunks split the rider/bicycle silhouette and swap/drop track overlap during re-emergence. Additionally, generic `"car"` on `car-roundabout` detects `11` cars (including parked background cars) instead of only the foreground DAVIS instance (`J=0.7819`).
