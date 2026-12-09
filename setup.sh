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
else
  .venv/bin/pip install -r requirements.txt
  .venv/bin/pip install --no-deps -e third_party/sam-hq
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

# 5. Pre-cache BiRefNet_lite weights under ./weights/hf_cache
.venv/bin/python -c "from transformers import AutoModelForImageSegmentation; AutoModelForImageSegmentation.from_pretrained('ZhengPeng7/BiRefNet_lite', trust_remote_code=True, cache_dir='weights/hf_cache'); print('BiRefNet_lite cached.')"

echo "Setup complete."
