"""
Context builder — orchestrates CV modules and returns a unified JSON context.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.cv_modules.detection import ObjectDetector
from src.cv_modules.classification import SceneClassifier
from src.cv_modules.visual_qa import VisualQA


# ---------------------------------------------------------------------------
# Pydantic schema for validation
# ---------------------------------------------------------------------------

class Detection(BaseModel):
    label: str
    confidence: float
    bbox: list[float]
    area: float


class DetectionResult(BaseModel):
    detections: list[Detection]
    annotated_image_path: str
    model_used: str
    inference_time_ms: float


class ClassificationResult(BaseModel):
    top_label: str
    scores: dict[str, float]
    inference_time_ms: float


class VQAItem(BaseModel):
    question: str
    answer: str
    inference_time_ms: float


class ImageContext(BaseModel):
    image_path: str
    timestamp: str
    detections: DetectionResult
    classification: ClassificationResult
    vqa: list[VQAItem]


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------

CONTEXT_DIR = Path("/a/mm/data/reports/contexts")


def build_context(image_path: str, config: dict) -> dict:
    """
    Run all CV modules on a single image and return a unified context dict.

    Parameters
    ----------
    image_path : str
        Absolute path to the image.
    config : dict
        Full MIRA config (e.g. loaded from configs/default.yaml).

    Returns
    -------
    dict — validated ImageContext as a plain dict, also saved to disk.
    """
    CONTEXT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Detection ---
    detector = ObjectDetector(config["detection"])
    det_result = detector.detect(image_path)

    # --- Classification ---
    classifier = SceneClassifier(config["classification"])
    cls_result = classifier.classify(image_path)

    # --- VQA ---
    vqa_module = VisualQA(config["vqa"])
    vqa_results = vqa_module.batch_answer(image_path)

    # --- Assemble & validate ---
    raw_context = {
        "image_path": image_path,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "detections": det_result,
        "classification": cls_result,
        "vqa": vqa_results,
    }

    validated = ImageContext(**raw_context)
    context_dict = validated.model_dump()

    # --- Persist ---
    stem = Path(image_path).stem
    out_path = CONTEXT_DIR / f"{stem}_context.json"
    out_path.write_text(json.dumps(context_dict, indent=2, default=str))
    print(f"[ContextBuilder] Saved context → {out_path}")

    return context_dict
