"""
VisualQA — BLIP-2 OPT-2.7B for visual question answering.
"""
from __future__ import annotations

import time

import torch
from PIL import Image
from transformers import Blip2ForConditionalGeneration, Blip2Processor


class VisualQA:
    """Visual QA using BLIP-2 Salesforce/blip2-opt-2.7b (fp16)."""

    MODEL_ID = "Salesforce/blip2-opt-2.7b"

    def __init__(self, config: dict) -> None:
        self.config = config
        model_id = config.get("model", self.MODEL_ID)
        self.default_questions: list[str] = config.get("questions", [
            "What objects are visible in this image?",
            "Is there any visible damage or anomaly?",
            "What is the condition of the main subject?",
            "What materials are present?",
        ])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[VisualQA] Loading {model_id} (fp16) on {self.device}…")
        self.processor = Blip2Processor.from_pretrained(model_id)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
        ).to(self.device)
        self.model.eval()
        print("[VisualQA] BLIP-2 loaded ✅")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def answer(self, image_path: str, question: str) -> dict:
        """
        Answer a single question about an image.

        Returns
        -------
        dict with keys: question, answer, inference_time_ms
        """
        image = Image.open(image_path).convert("RGB")
        t0 = time.perf_counter()
        inputs = self.processor(image, question, return_tensors="pt").to(
            self.device, torch.float16
        )
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=128)
        answer_text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()
        elapsed_ms = (time.perf_counter() - t0) * 1000

        return {
            "question": question,
            "answer": answer_text,
            "inference_time_ms": round(elapsed_ms, 2),
        }

    def batch_answer(
        self,
        image_path: str,
        questions: list[str] | None = None,
    ) -> list[dict]:
        """
        Answer multiple questions about the same image.

        Returns
        -------
        list of dicts, one per question
        """
        questions = questions or self.default_questions
        return [self.answer(image_path, q) for q in questions]
