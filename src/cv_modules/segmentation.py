"""
Segmentation stub — SAM 2 hiera-large via Meta's sam2 package.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
from PIL import Image


class Segmenter:
    """SAM 2 segmentation wrapper using Meta's sam2 package."""

    MODEL_CFG = "sam2_hiera_l.yaml"
    CHECKPOINT = "/a/mm/data/hf_cache/models--facebook--sam2-hiera-large/snapshots"

    def __init__(self, config: dict) -> None:
        self.config = config
        self.device = config.get("device", "cuda")
        print(f"[Segmenter] Loading SAM 2 hiera-large on {self.device}…")

        try:
            from sam2.build_sam import build_sam2  # type: ignore
            from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore

            # Find the checkpoint file in hf_cache
            ckpt_dir = Path(self.CHECKPOINT)
            ckpt_files = list(ckpt_dir.glob("**/sam2_hiera_large.pt")) if ckpt_dir.exists() else []
            if not ckpt_files:
                # Fallback: find any .pt file in the sam2 snapshot
                ckpt_files = list(ckpt_dir.glob("**/*.pt")) if ckpt_dir.exists() else []

            if ckpt_files:
                checkpoint = str(ckpt_files[0])
                self.predictor = SAM2ImagePredictor(
                    build_sam2(self.MODEL_CFG, checkpoint, device=self.device)
                )
            else:
                raise FileNotFoundError("SAM 2 checkpoint not found. Run download_models.py first.")

        except ImportError:
            print("[Segmenter] sam2 package not installed — segmentation disabled.")
            self.predictor = None

        print("[Segmenter] SAM 2 loaded ✅")

    def segment(self, image_path: str, bboxes: list[list[float]] | None = None) -> dict:
        """
        Segment objects in an image, optionally guided by bounding boxes.

        Returns
        -------
        dict with keys: masks (list), inference_time_ms
        """
        if self.predictor is None:
            return {"masks": [], "inference_time_ms": 0.0, "error": "SAM2 not available"}

        image = Image.open(image_path).convert("RGB")
        import numpy as np
        img_np = np.array(image)

        t0 = time.perf_counter()
        with torch.inference_mode():
            self.predictor.set_image(img_np)
            if bboxes:
                import numpy as np as np2
                masks, scores, _ = self.predictor.predict(
                    box=np2.array(bboxes),
                    multimask_output=False,
                )
            else:
                masks, scores, _ = self.predictor.predict(multimask_output=False)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return {
            "masks": masks.tolist() if hasattr(masks, "tolist") else [],
            "scores": scores.tolist() if hasattr(scores, "tolist") else [],
            "inference_time_ms": round(elapsed_ms, 2),
        }
