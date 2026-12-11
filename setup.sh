#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

mkdir -p third_party weights data/samples data/eval outputs/masks outputs/cutouts outputs/overlays outputs/comparisons outputs/video docs/patches

# 1. Clone third-party repos if not already present
if [ ! -d "third_party/BiRefNet" ]; then
  git clone --depth 1 https://github.com/ZhengPeng7/BiRefNet third_party/BiRefNet
fi
if [ ! -d "third_party/sam-hq" ]; then
  git clone --depth 1 https://github.com/SysCV/sam-hq third_party/sam-hq
fi
if [ ! -d "third_party/segment-anything" ]; then
  git clone --depth 1 https://github.com/facebookresearch/segment-anything third_party/segment-anything
fi
if [ ! -d "third_party/Grounded-SAM-2" ]; then
  git clone --depth 1 https://github.com/IDEA-Research/Grounded-SAM-2 third_party/Grounded-SAM-2
fi
if [ ! -d "third_party/GroundingDINO" ]; then
  git clone --depth 1 https://github.com/IDEA-Research/GroundingDINO third_party/GroundingDINO
fi
if [ ! -d "third_party/sam2" ]; then
  git clone --depth 1 https://github.com/facebookresearch/sam2 third_party/sam2
fi

# 2. Create virtual environment if missing
if [ ! -d ".venv" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv .venv --python 3.11
  else
    python3 -m venv .venv
  fi
fi

# 3. Install pinned dependencies
if command -v uv >/dev/null 2>&1; then
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python --no-deps -e third_party/sam-hq
  SAM2_BUILD_CUDA=0 uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e third_party/sam2
else
  .venv/bin/pip install -r requirements.txt
  .venv/bin/pip install --no-deps -e third_party/sam-hq
  SAM2_BUILD_CUDA=0 .venv/bin/pip install --no-deps --no-build-isolation -e third_party/sam2
fi

# 4. Download checkpoints under ./weights/
if [ ! -f "weights/sam_hq_vit_tiny.pth" ]; then
  echo "Downloading Light HQ-SAM (vit_tiny) checkpoint..."
  curl -L -o weights/sam_hq_vit_tiny.pth https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_tiny.pth
fi

if [ ! -f "weights/sam_vit_b_01ec64.pth" ]; then
  echo "Downloading Plain SAM (vit_b) baseline checkpoint..."
  curl -L -o weights/sam_vit_b_01ec64.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
fi

if [ ! -f "weights/sam2.1_hiera_tiny.pt" ]; then
  echo "Downloading SAM 2.1 hiera_tiny checkpoint..."
  curl -L -o weights/sam2.1_hiera_tiny.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
fi

# 5. Pre-cache BiRefNet_lite and Grounding DINO tiny under ./weights/hf_cache
.venv/bin/python -c "from transformers import AutoModelForImageSegmentation; AutoModelForImageSegmentation.from_pretrained('ZhengPeng7/BiRefNet_lite', trust_remote_code=True, cache_dir='weights/hf_cache'); print('BiRefNet_lite cached.')"
.venv/bin/python -c "from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection; AutoProcessor.from_pretrained('IDEA-Research/grounding-dino-tiny', cache_dir='weights/hf_cache'); AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-tiny', cache_dir='weights/hf_cache'); print('Grounding DINO tiny cached.')"

echo "Setup complete."
