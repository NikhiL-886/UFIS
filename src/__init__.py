"""Unified Fine Image Segmentation (UFIS) integration package."""

from .pipeline import SegmentationPipeline, get_pipeline, save_outputs, segment

__all__ = ["SegmentationPipeline", "get_pipeline", "save_outputs", "segment"]
