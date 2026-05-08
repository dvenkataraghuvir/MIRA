"""
MIRA LLM Agent — orchestrates LangChain ReAct agent with LLaVA backbone.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from langchain.agents import AgentExecutor, create_react_agent  # type: ignore
from langchain.prompts import PromptTemplate  # type: ignore
from transformers import (
    LlavaForConditionalGeneration,
    LlavaProcessor,
    pipeline,
)

from src.agent.prompts import SYSTEM_PROMPT, PER_IMAGE_REPORT_TEMPLATE
from src.agent.tools import (
    read_detection_result,
    read_classification_result,
    read_vqa_result,
    save_report,
)


TOOLS = [read_detection_result, read_classification_result, read_vqa_result, save_report]


class MIRAAgent:
    """LLaVA-1.5-7B backed reasoning agent."""

    MODEL_ID = "llava-hf/llava-1.5-7b-hf"

    def __init__(self, config: dict) -> None:
        self.config = config
        model_id = config.get("llm", self.MODEL_ID)
        self.max_iterations: int = config.get("max_iterations", 5)
        self.temperature: float = config.get("temperature", 0.2)
        self.load_in_8bit: bool = config.get("load_in_8bit", True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"[MIRAAgent] Loading {model_id} (8-bit={self.load_in_8bit})…")
        self.processor = LlavaProcessor.from_pretrained(model_id)
        self.llava_model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            load_in_8bit=self.load_in_8bit,
            device_map="auto",
        )
        self.llava_model.eval()

        # Text-only pipeline for the LangChain ReAct loop
        self._pipe = pipeline(
            "text-generation",
            model=model_id,
            tokenizer=self.processor.tokenizer,
            max_new_tokens=512,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
        )
        print("[MIRAAgent] LLaVA agent ready ✅")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyse_image(self, context: dict) -> str:
        """
        Given a fully built context dict (from context_builder), produce
        a per-image markdown report.

        Parameters
        ----------
        context : dict
            Output of context_builder.build_context()

        Returns
        -------
        str — markdown report
        """
        image_name = Path(context.get("image_path", "unknown")).name
        detections = context.get("detections", {}).get("detections", [])
        classification = context.get("classification", {})
        vqa_results = context.get("vqa", [])

        detection_summary = self._format_detections(detections)
        vqa_summary = self._format_vqa(vqa_results)
        top_label = classification.get("top_label", "unknown")
        top_confidence = classification.get("scores", {}).get(top_label, 0.0)

        # Ask LLaVA for deeper analysis
        agent_analysis = self._llava_analyse(context)

        return PER_IMAGE_REPORT_TEMPLATE.format(
            image_name=image_name,
            detection_summary=detection_summary,
            top_label=top_label,
            top_confidence=top_confidence,
            vqa_summary=vqa_summary,
            agent_analysis=agent_analysis,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _format_detections(self, detections: list[dict]) -> str:
        if not detections:
            return "  No objects detected above threshold."
        return "\n".join(
            f"  • {d['label']} — confidence {d['confidence']:.2%}, "
            f"bbox {d['bbox']}, area {d['area']:.0f}px²"
            for d in detections
        )

    def _format_vqa(self, vqa_results: list[dict]) -> str:
        lines = []
        for item in vqa_results:
            lines.append(f"  **Q:** {item['question']}")
            lines.append(f"  **A:** {item['answer']}\n")
        return "\n".join(lines) if lines else "  No VQA results."

    def _llava_analyse(self, context: dict) -> str:
        """Build a text prompt from the context and query LLaVA."""
        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Context JSON:\n{json.dumps(context, indent=2, default=str)[:3000]}\n\n"
            "Based on the above CV outputs, provide your structured analysis:"
        )
        output = self._pipe(prompt)[0]["generated_text"]
        # Strip the prompt echo if present
        if prompt in output:
            output = output.replace(prompt, "").strip()
        return output[:2000]  # truncate for report
