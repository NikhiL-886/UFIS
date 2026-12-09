# Demo Recording Verification & Production Report

## Step 0 — Environment & Tool Discovery
- **OS & Kernel:** Arch Linux (`Linux 6.17.9-arch1-1 #1 SMP PREEMPT_DYNAMIC x86_64`)
- **Display Server:** Wayland (`WAYLAND_DISPLAY=wayland-1`, Hyprland compositor) + XWayland (`DISPLAY=:1`) + virtual X11 framebuffer (`Xvfb`)
- **Tool Availability Check:**
  - Present: `ffmpeg` (`n8.0.1`, with `drawtext` and `xfade`), `ffprobe`, `wf-recorder`, `Xvfb`, `kitty` (`0.44.0`), `google-chrome-stable` (`146.0.7680.164`), `firefox`, Noto fonts (`NotoSans-Bold.ttf`, `NotoSansMono-Regular.ttf`).
  - Installed lightweight Python automation helper: `playwright==1.65.3` + `greenlet==3.5.6` into `.venv/` (driving existing `/usr/bin/google-chrome-stable` with `--ozone-platform=x11` — no browser binaries downloaded).
  - Absent: `obs` / `obs-cli`, `peek`, `simplescreenrecorder`, `xdotool`, `ydotool`, `espeak-ng`, `piper`, `spd-say`, `mmdc`.
- **Chosen Recording Method & Rationale:**
  - **Browser scenes (`02, 05, 06, 07, 08, 09`):** Priority #1 **Playwright (Python)** driving `/usr/bin/google-chrome-stable` at `1920x1080` inside an isolated `Xvfb :99` display, captured via Priority #2 **`ffmpeg -f x11grab`** at `1920x1080`, `30 fps`, `libx264`, `yuv420p` (used `x11grab` instead of Playwright's `record_video_dir` because `~/.cache/ms-playwright/ffmpeg-1013/ffmpeg-linux` was not present, and `x11grab` records native 30 fps H.264 directly while isolating the recording from desktop notifications/personal windows).
  - **Terminal scenes (`03, 04`):** `kitty` (`font_size=20`, dark theme `#0d1117`, title `"Unified Fine Image Segmentation"`, `PS1="ufis $ "`) inside `Xvfb :99` with `kitty @ send-text` typing delay (`40 ms/char`), captured via `ffmpeg -f x11grab` (`-draw_mouse 0`). Home directory paths were mapped to `~` via a shell function for `make` so no personal username appears on screen.
  - **Title & Closing Cards (`01, 10`):** Generated with `Pillow` (`1920x1080`) + `ffmpeg` using real project outputs (`outputs/comparisons/failure_camouflaged_nc4k_09.png`).
  - **Narration / Audio:** No local TTS (`espeak-ng`, `piper`) or local royalty-free music track exists on this machine, so burned-in lower-third captions (`>= 36 px`) and `outputs/demo/demo.srt` were exported without synthetic/external audio.

---

## Scene Inventory, Raw Clips & Edits

| Scene | Raw Clip Used | Raw Dur | Edited Dur | Timeline Window (with 0.3s xfades) | Edits / Notes |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `scene_01` | `raw/scene_01.mp4` | `20.30s` | `20.30s` | `0:00.0 – 0:20.0` | Title card with verbatim problem statement & `[YOUR NAME] - [ROLL NO] - [GUIDE]` placeholder |
| `scene_02` | `raw/scene_02.mp4` | `30.30s` | `30.30s` | `0:20.0 – 0:50.0` | Rendered `docs/README.md` Mermaid diagram + folder tree + authors attribution |
| `scene_03` | `raw/scene_03_v2.mp4` | `30.53s` | `30.53s` | `0:50.0 – 1:20.2` | Live `make test` (`10 passed in 15.68s`); `scene_03.mp4` superseded by `_v2` to mask `/home/<user>` |
| `scene_04` | `raw/scene_04_v2.mp4` | `35.53s` | `31.00s` | `1:20.2 – 1:50.9` | Live `src.cli` + `stat` + PIL verification; trimmed trailing idle hold to `31.0s`; `_v2` masked owner column |
| `scene_05` | `raw/scene_05_v2.mp4` | `58.53s` | `62.53s` | `1:50.9 – 2:53.2` | Live Gradio Tab 1 across 4 use cases (`product_00`, `thin_02`, `camouflaged_01`, `portrait_01`); `+4.0s` final frame hold; dynamic per-use-case lower-thirds |
| `scene_06` | `raw/scene_06.mp4` | `21.03s` | `30.03s` | `2:53.2 – 3:22.9` | Live Gradio Tab 2: 2-click interactive box isolating left gold neckring via HQ-SAM; `+9.0s` final frame hold |
| `scene_07` | `raw/scene_07.mp4` | `16.53s` | `26.03s` | `3:22.9 – 3:48.6` | Live Gradio Tab 3: `Plain SAM vs HQ-SAM vs BiRefNet` comparison grid on `portrait_01.jpg`; `+9.5s` hold |
| `scene_08` | `raw/scene_08_v5.mp4` | `36.03s` | `25.03s` | `3:48.6 – 4:13.4` | Live Gradio Tab 4 (`sample_clip.mp4`, 120 frames); `6.5s..26.5s` inference wait **sped up 4x** with on-screen badge; `1x` green-screen playback + `+4.0s` hold |
| `scene_09` | `raw/scene_09.mp4` | `20.30s` | `25.30s` | `4:13.4 – 4:38.4` | Exact `docs/RESULTS.md` (`outputs/eval_summary.md`) 48-pair table + `compare_portrait_hair.png` + `compare_product.png`; `+5.0s` hold |
| `scene_10` | `raw/scene_10.mp4` | `10.30s` | `14.30s` | `4:38.4 – 4:52.7` | Real failure (`camouflaged_nc4k_09.jpg`, BiRefNet IoU `0.000` vs HQ-SAM box), limitations & references; `+4.0s` hold |

*(Previous unused takes `scene_03.mp4`, `scene_04.mp4`, `scene_05.mp4`, `scene_08.mp4`..`scene_08_v4.mp4` remain preserved untouched in `outputs/demo/raw/`.)*

---

## Final Export Verification (`ffprobe`)

### 1080p Master (`outputs/demo/Unified_Fine_Image_Segmentation_demo.mp4`)
```text
codec_name=h264
codec_type=video
width=1920
height=1080
pix_fmt=yuv420p
r_frame_rate=30/1
duration=292.700000
size=10876930 (10.37 MB <= 300 MB)
bit_rate=297285
audio_stream=absent (no local TTS; captions + demo.srt exported)
```

### 720p Portable Copy (`outputs/demo/Unified_Fine_Image_Segmentation_demo_720p.mp4`)
```text
codec_name=h264
codec_type=video
width=1280
height=720
pix_fmt=yuv420p
r_frame_rate=30/1
duration=292.700000
size=5570291 (5.31 MB)
bit_rate=152245
```

---

## Shot-List & Contact Sheet Verification Checklist
Contact sheet generated via `ffmpeg -vf "fps=1/10,scale=384:216,tile=5x6"` (`outputs/demo/contact_sheet.jpg`) and visually inspected:
- [x] Title card (`0:00–0:20`) with verbatim problem statement & `[YOUR NAME] - [ROLL NO] - [GUIDE]` placeholder
- [x] Architecture Mermaid diagram (`docs/README.md`) + folder tree + original authors attribution (`0:20–0:50`)
- [x] `make test` terminal capture ending on `10 passed in 15.68s` (`0:50–1:20`)
- [x] `python -m src.cli` terminal capture + generated file verification (`1:20–1:50`)
- [x] Use Case 1: Product background removal (`product_00.jpg`) in Gradio Tab `Auto segmentation`
- [x] Use Case 2: Thin-structure segmentation (`thin_02.jpg`) in Gradio Tab `Auto segmentation`
- [x] Use Case 3: Camouflaged wildlife (`camouflaged_01.jpg`) in Gradio Tab `Auto segmentation`
- [x] Use Case 4: Portrait / windblown hair matting (`portrait_01.jpg`) in Gradio Tab `Auto segmentation`
- [x] Use Case 6: Interactive 2-click box-prompt refinement in Gradio Tab `Box-prompt refinement`
- [x] Gradio Tab `Compare models`: Plain SAM vs HQ-SAM vs BiRefNet on `portrait_01.jpg`
- [x] Use Case 5: Gradio Tab `Video` cutting out 120-frame `sample_clip.mp4` (`6.25 FPS` measured; `4x` wait speed-up labeled)
- [x] `docs/RESULTS.md` exact quantitative table (`0.8659`, `0.8591`, `0.8187` overall S-measure) + comparison grids
- [x] Real failure case (`camouflaged_nc4k_09.jpg`) + limitations + references
- [x] Zero black frames, zero error dialogs, zero cut-off windows, zero personal paths/usernames/secrets visible
