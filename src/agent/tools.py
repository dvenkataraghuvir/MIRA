"""
Agent tools — callable functions exposed to the LangChain agent.
"""
from __future__ import annotations

import json
from pathlib import Path

from langchain.tools import tool  # type: ignore


@tool
def read_detection_result(json_path: str) -> str:
    """Read and summarise an ObjectDetector JSON result from disk."""
    data = json.loads(Path(json_path).read_text())
    detections = data.get("detections", [])
    if not detections:
        return "No objects detected."
    lines = [
        f"  • {d['label']} (conf={d['confidence']:.2f}, bbox={d['bbox']})"
        for d in detections
    ]
    return f"Detected {len(detections)} objects:\n" + "\n".join(lines)


@tool
def read_classification_result(json_path: str) -> str:
    """Read and summarise a SceneClassifier JSON result from disk."""
    data = json.loads(Path(json_path).read_text())
    top = data.get("top_label", "unknown")
    scores = data.get("scores", {})
    top3 = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
    lines = [f"  {label}: {score:.2%}" for label, score in top3]
    return f"Top label: {top}\nTop-3 scores:\n" + "\n".join(lines)


@tool
def read_vqa_result(json_path: str) -> str:
    """Read and summarise a VisualQA JSON result from disk."""
    data = json.loads(Path(json_path).read_text())
    qa_pairs = data.get("qa_pairs", [])
    lines = [f"  Q: {item['question']}\n  A: {item['answer']}" for item in qa_pairs]
    return "\n\n".join(lines) if lines else "No VQA results."


@tool
def save_report(report_text: str, output_path: str) -> str:
    """Save a text report to disk and return a confirmation message."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report_text)
    return f"Report saved to {output_path}"
