"""
Gradio demo app for MIRA — upload images and get a full analysis report.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr  # type: ignore

from src.pipeline import MIRAPipeline

# ---------------------------------------------------------------------------
# Initialise pipeline (lazy — only loads on first request)
# ---------------------------------------------------------------------------
_pipeline: MIRAPipeline | None = None


def get_pipeline() -> MIRAPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = MIRAPipeline()
    return _pipeline


# ---------------------------------------------------------------------------
# Gradio handler
# ---------------------------------------------------------------------------

def analyse(images: list) -> tuple[str, str]:
    """
    Gradio callback: receive uploaded images, run MIRA, return reports.

    Returns
    -------
    (markdown_report: str, json_preview: str)
    """
    if not images:
        return "⚠️ Please upload at least one image.", "{}"

    image_paths = [img.name for img in images]  # Gradio File objects
    pipeline = get_pipeline()
    results = pipeline.run(image_paths)

    # Combine per-image markdown reports
    md = "\n\n---\n\n".join(results["image_reports"])

    # Cross-image summary
    cross = results.get("cross_image_summary", {})
    md += "\n\n## Cross-Image Summary\n"
    md += f"- **Common objects:** {', '.join(cross.get('common_objects', [])) or 'None'}\n"
    md += f"- **Most anomalous:** {cross.get('most_anomalous', 'N/A')}\n"
    md += f"- **Normal-condition score:** {cross.get('anomaly_score', 0):.4f}\n"

    json_preview = json.dumps(cross, indent=2, default=str)
    return md, json_preview


# ---------------------------------------------------------------------------
# Build Gradio interface
# ---------------------------------------------------------------------------

with gr.Blocks(title="MIRA — Multi-Image Reasoning Agent") as demo:
    gr.Markdown("""
    # 🔍 MIRA — Multi-Image Reasoning Agent
    Upload one or more images to run the full CV + LLM analysis pipeline.
    """)

    with gr.Row():
        image_input = gr.File(
            label="Upload Images",
            file_count="multiple",
            file_types=["image"],
        )
        run_btn = gr.Button("▶ Run MIRA", variant="primary")

    with gr.Row():
        report_output = gr.Markdown(label="Report")
        json_output = gr.Code(language="json", label="Cross-Image JSON")

    run_btn.click(
        fn=analyse,
        inputs=[image_input],
        outputs=[report_output, json_output],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
