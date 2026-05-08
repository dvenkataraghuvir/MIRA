"""
Segmentation stub — SAM 2 hiera-large.
Full implementation will be fleshed out once SAM 2 API is finalized.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
from PIL import Image


class Segmenter:
    """SAM 2 segmentation wrapper."""

    MODEL_ID = "facebook/sam2-hiera-large"

    def __init__(self, config: dict) -> None:
        self.config = config
        model_id = config.get("model", self.MODEL_ID)
        self.device = config.get("device", "cuda")
        print(f"[Segmenter] Loading {model_id}…")
        from transformers import Sam2Model, Sam2Processor  # type: ignore

        self.processor = Sam2Processor.from_pretrained(model_id)
        self.model = Sam2Model.from_pretrained(model_id).to(self.device)
        self.model.eval()
        print("[Segmenter] SAM 2 loaded ✅")

    def segment(self, image_path: str, bboxes: list[list[float]] | None = None) -> dict:
        """
        Segment objects in an image, optionally guided by bounding boxes.

        Returns
        -------
        dict with keys: masks (list of binary arrays), inference_time_ms
        """
        image = Image.open(image_path).convert("RGB")
        t0 = time.perf_counter()

        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        # Post-processing: placeholder — real mask extraction depends on SAM2 API
        masks = outputs.get("pred_masks", [])

        return {
            "masks": masks,
            "inference_time_ms": round(elapsed_ms, 2),
        }
