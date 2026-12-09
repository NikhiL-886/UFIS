# Demo Production Script & Shot List

- **Project:** Unified Fine Image Segmentation
- **Target Duration:** `5:00` (acceptable `4:30`–`5:30`)
- **Resolution / Format:** `1920x1080`, `30 fps`, `libx264`, `yuv420p`
- **TTS / Audio:** No local TTS (`espeak-ng`, `piper`) installed on this host; exporting crisp burned-in lower-third captions (`>= 36 px`) + `outputs/demo/demo.srt` subtitles.

---

## Shot List

| Scene | Timestamp | Target Raw Dur | Source | Action / Commands / Clicks | Lower-Third Caption |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `scene_01` | `0:00–0:20` | `20.3s` | PIL + ffmpeg card | Display project title, problem statement, and placeholder `[YOUR NAME] - [ROLL NO] - [GUIDE]` | `Unified Fine Image Segmentation — End-to-End Demo` |
| `scene_02` | `0:20–0:50` | `30.3s` | Chrome (Playwright) on Xvfb + ffmpeg | Show rendered Mermaid architecture diagram from `docs/README.md` + project folder tree | `Architecture: Integrates BiRefNet + HQ-SAM (original authors' models)` |
| `scene_03` | `0:50–1:20` | `30.3s` | Kitty terminal on Xvfb + ffmpeg | Type `make test` cleanly (`PS1="ufis $ "`), run pytest suite, hold >= 4s on `10 passed` summary (middle accelerated if > 25s with on-screen speed badge) | `Verification: Running 10-test pytest suite (make test)` |
| `scene_04` | `1:20–1:50` | `30.3s` | Kitty terminal on Xvfb + ffmpeg | Type `.venv/bin/python -m src.cli --input data/samples/portrait/portrait_01.jpg --output outputs/demo/cli_sample --mode auto` and list generated files (`ls -lh outputs/demo/cli_sample`) | `CLI Inference: Generates mask, RGBA cutout, and overlay PNGs` |
| `scene_05` | `1:50–3:15` | `85.3s` | Playwright + Chrome (Gradio Tab 1) | Tab `Auto segmentation`: run 4 sample images sequentially (`product_00.jpg`, `thin_02.jpg`, `camouflaged_01.jpg`, `portrait_01.jpg`); hold >= 3s on each Mask/Cutout/Overlay | `Auto Segmentation: Product, Thin Structures, Camouflaged, Portrait Hair` |
| `scene_06` | `3:15–3:45` | `30.3s` | Playwright + Chrome (Gradio Tab 2) | Tab `Box-prompt refinement`: upload `product_00.jpg`, click 2 corners around left gold neckring to draw box, click `Run Prompt Segmentation`, show isolated mask/cutout/overlay | `Use Case 6: Interactive HQ-SAM Box-Prompt Refinement` |
| `scene_07` | `3:45–4:10` | `25.3s` | Playwright + Chrome (Gradio Tab 3) | Tab `Compare models`: upload `portrait_01.jpg`, click `Compare Plain SAM vs HQ-SAM vs BiRefNet`, show 4-panel grid | `Model Comparison: Plain SAM vs HQ-SAM vs BiRefNet` |
| `scene_08` | `4:10–4:30` | `20.3s` | Playwright + Chrome (Gradio Tab 4) | Tab `Video`: upload `data/samples/video/sample_clip.mp4`, click `Segment Video Frame-by-Frame`, show cutout video & measured FPS (`6.25 FPS`) | `Use Case 5: Frame-by-Frame Video Segmentation (6.25 FPS on RTX 3050)` |
| `scene_09` | `4:30–4:50` | `20.3s` | Chrome (Playwright) on Xvfb + ffmpeg | Open formatted `docs/RESULTS.md` evaluation table (48 pairs) and real comparison grids (`compare_portrait_hair.png`, `compare_product.png`) | `Quantitative Evaluation: 48 Benchmark Pairs (DIS5K, NC4K, P3M-10K, DUTS)` |
| `scene_10` | `4:50–5:00` | `10.3s` | PIL + ffmpeg card | Display real failure case (`failure_camouflaged_nc4k_09.png`: Chameleon IoU 0.000 unprompted), limitations, and closing citations (`BiRefNet`, `HQ-SAM`, `SAM`) | `Failure Case, Limitations & References` |

---

## Sample Inputs Verified
1. **Product / mesh:** `data/samples/product/product_00.jpg`
2. **Thin structures:** `data/samples/thin/thin_02.jpg`
3. **Camouflaged:** `data/samples/camouflaged/camouflaged_01.jpg`
4. **Portrait / hair:** `data/samples/portrait/portrait_01.jpg`
5. **Video clip:** `data/samples/video/sample_clip.mp4` (`120` frames, `6.0s`, `20.0 FPS`)
6. **Box prompt:** `data/samples/product/product_00.jpg` (left gold neckring box)
