"""Central configuration and hardware detection for Unified Fine Image Segmentation."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"
BIREFNET_DIR = THIRD_PARTY_DIR / "BiRefNet"
SAM_HQ_DIR = THIRD_PARTY_DIR / "sam-hq"
SAM_DIR = THIRD_PARTY_DIR / "segment-anything"
SAM2_DIR = THIRD_PARTY_DIR / "sam2"
GROUNDING_DINO_DIR = THIRD_PARTY_DIR / "GroundingDINO"
GROUNDED_SAM2_DIR = THIRD_PARTY_DIR / "Grounded-SAM-2"

WEIGHTS_DIR = PROJECT_ROOT / "weights"
HF_CACHE_DIR = WEIGHTS_DIR / "hf_cache"
DATA_DIR = PROJECT_ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"
EVAL_DIR = DATA_DIR / "eval"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def detect_hardware() -> dict[str, Any]:
    """Detect CPU, RAM, and CUDA GPU availability/VRAM."""
    cuda_available = torch.cuda.is_available()
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda if cuda_available else None,
        "gpu_name": None,
        "vram_total_gb": 0.0,
        "vram_free_gb": 0.0,
        "cpu_count": os.cpu_count() or 1,
    }
    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        info["gpu_name"] = props.name
        info["vram_total_gb"] = round(total_bytes / (1024**3), 2)
        info["vram_free_gb"] = round(free_bytes / (1024**3), 2)
    return info


@dataclass
class RuntimeConfig:
    """Runtime model and memory configuration adapted to available VRAM."""

    device: str
    use_fp16: bool
    birefnet_model_id: str
    birefnet_input_size: tuple[int, int]
    hq_sam_model_type: str
    hq_sam_checkpoint: Path
    sam_model_type: str
    sam_checkpoint: Path
    yoloe_checkpoint: Path
    florence_model_id: str = "florence-community/Florence-2-base-ft"
    grounding_dino_model_id: str = "IDEA-Research/grounding-dino-tiny"
    sam2_checkpoint: Path = WEIGHTS_DIR / "sam2.1_hiera_tiny.pt"
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_t.yaml"
    batch_size: int = 1

    @classmethod
    def auto(cls) -> "RuntimeConfig":
        """Choose defaults tailored to hardware (< 8 GB VRAM uses lite + fp16 + batch 1)."""
        hw = detect_hardware()
        has_cuda = hw["cuda_available"]
        low_vram = (not has_cuda) or (hw["vram_total_gb"] < 8.0)

        # On < 8 GB VRAM (e.g., RTX 3050 6 GB), use BiRefNet_lite + fp16 + batch_size=1.
        # 768x768 keeps peak VRAM comfortable while preserving fine edges; 1024x1024 also
        # fits in fp16 for BiRefNet_lite and can be overridden via BIREFNET_RES env var.
        res_env = os.environ.get("UFIS_BIREFNET_SIZE")
        if res_env:
            size_val = int(res_env)
            input_size = (size_val, size_val)
        elif low_vram:
            input_size = (768, 768)
        else:
            input_size = (1024, 1024)

        birefnet_id = os.environ.get(
            "UFIS_BIREFNET_MODEL",
            "ZhengPeng7/BiRefNet_lite" if low_vram else "ZhengPeng7/BiRefNet",
        )

        # Prefer vit_tiny for Light HQ-SAM on tight VRAM; fall back to vit_b if present.
        hq_tiny = WEIGHTS_DIR / "sam_hq_vit_tiny.pth"
        hq_vit_b = WEIGHTS_DIR / "sam_hq_vit_b.pth"
        if low_vram or hq_tiny.exists() or not hq_vit_b.exists():
            hq_type, hq_ckpt = "vit_tiny", hq_tiny
        else:
            hq_type, hq_ckpt = "vit_b", hq_vit_b

        return cls(
            device="cuda" if has_cuda else "cpu",
            use_fp16=has_cuda,
            birefnet_model_id=birefnet_id,
            birefnet_input_size=input_size,
            hq_sam_model_type=hq_type,
            hq_sam_checkpoint=hq_ckpt,
            sam_model_type="vit_b",
            sam_checkpoint=WEIGHTS_DIR / "sam_vit_b_01ec64.pth",
            yoloe_checkpoint=WEIGHTS_DIR / "yoloe-11s-seg.pt",
            florence_model_id=os.environ.get("UFIS_FLORENCE_MODEL", "florence-community/Florence-2-base-ft"),
            grounding_dino_model_id=os.environ.get("UFIS_GROUNDING_DINO_MODEL", "IDEA-Research/grounding-dino-tiny"),
            sam2_checkpoint=WEIGHTS_DIR / "sam2.1_hiera_tiny.pt",
            sam2_config="configs/sam2.1/sam2.1_hiera_t.yaml",
            batch_size=1,
        )
