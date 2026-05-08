"""
Prompt constants for the MIRA LLM agent.
"""

# ---------------------------------------------------------------------------
# System-level instruction given to the LLM at every call
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are MIRA — a Multi-Image Reasoning Agent specialised in
visual inspection and anomaly detection for industrial and scientific imagery.

You have access to structured outputs from several computer-vision modules:
  • ObjectDetector  — bounding boxes, labels, confidence scores
  • SceneClassifier — CLIP zero-shot scene labels with probabilities
  • VisualQA        — BLIP-2 answers to targeted questions

Your job is to synthesise these outputs into coherent, factual, and concise
reports. Do NOT hallucinate objects or conditions that are not supported by
the CV module outputs. When uncertain, say so explicitly.

Always structure your responses as:
  1. Observation summary
  2. Anomaly / defect assessment
  3. Confidence level (High / Medium / Low)
  4. Recommended next action
"""

# ---------------------------------------------------------------------------
# Per-image report template (filled with .format(**ctx))
# ---------------------------------------------------------------------------
PER_IMAGE_REPORT_TEMPLATE = """
## Image Report: {image_name}

### Detected Objects
{detection_summary}

### Scene Classification
Top label : {top_label}
Confidence: {top_confidence:.1%}

### Visual Q&A
{vqa_summary}

### Agent Analysis
{agent_analysis}
"""

# ---------------------------------------------------------------------------
# Cross-image summary template
# ---------------------------------------------------------------------------
CROSS_IMAGE_SUMMARY_TEMPLATE = """
## Cross-Image Summary ({n_images} images analysed)

### Common Objects (present in all images)
{common_objects}

### Unique Objects per Image
{unique_objects}

### Most Anomalous Image
Image : {most_anomalous_image}
Reason: {anomaly_reason}

### Overall Assessment
{overall_assessment}
"""

# ---------------------------------------------------------------------------
# Caption-fusion prompt — merges BLIP-2 and LLaVA captions
# ---------------------------------------------------------------------------
CAPTION_FUSION_PROMPT = """You are given two captions of the same image generated
by different vision-language models. Your task is to produce a single, unified
caption that:
  - Is factually accurate (remove contradictions, favour the more detailed claim)
  - Is concise (≤ 3 sentences)
  - Preserves any anomaly or defect mentions from either caption

BLIP-2 caption:
{blip2_caption}

LLaVA caption:
{llava_caption}

Unified caption:"""
