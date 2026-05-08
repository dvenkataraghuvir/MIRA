"""
SceneClassifier — zero-shot classification via CLIP.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class SceneClassifier:
    """Zero-shot scene classification using CLIP ViT-L/14."""

    MODEL_ID = "openai/clip-vit-large-patch14"

    def __init__(self, config: dict) -> None:
        self.config = config
        model_id = config.get("model", self.MODEL_ID)
        self.default_labels: list[str] = config.get("candidate_labels", [
            "industrial component",
            "damaged surface",
            "normal condition",
            "mechanical part",
            "electronic component",
            "anomaly detected",
        ])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[SceneClassifier] Loading {model_id} on {self.device}…")
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        print("[SceneClassifier] CLIP loaded ✅")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self, image_path: str, labels: list[str] | None = None) -> dict:
        """
        Classify an image against a set of text labels.

        Parameters
        ----------
        image_path : str
            Path to the image file.
        labels : list[str] | None
            Candidate labels. Falls back to config labels if None.

        Returns
        -------
        dict with keys: top_label, scores, inference_time_ms
        """
        labels = labels or self.default_labels
        image = Image.open(image_path).convert("RGB")

        t0 = time.perf_counter()
        inputs = self.processor(
            text=labels,
            images=image,
            return_tensors="pt",
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits_per_image  # [1, num_labels]
            probs = logits.softmax(dim=-1).squeeze().tolist()

        elapsed_ms = (time.perf_counter() - t0) * 1000

        if isinstance(probs, float):
            probs = [probs]

        scores = {label: round(prob, 6) for label, prob in zip(labels, probs)}
        top_label = max(scores, key=scores.__getitem__)

        return {
            "top_label": top_label,
            "scores": scores,
            "inference_time_ms": round(elapsed_ms, 2),
        }
