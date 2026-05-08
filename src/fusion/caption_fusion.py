"""
Caption fusion — merge captions from BLIP-2 and LLaVA via LLM.
"""
from __future__ import annotations

from src.agent.prompts import CAPTION_FUSION_PROMPT


def fuse_captions(
    blip2_caption: str,
    llava_caption: str,
    llm_pipeline,  # a HuggingFace text-generation pipeline
) -> str:
    """
    Merge two captions from different VLMs into one unified caption.

    Parameters
    ----------
    blip2_caption : str
    llava_caption : str
    llm_pipeline  : transformers Pipeline
        Text-generation pipeline (e.g. from MIRAAgent._pipe).

    Returns
    -------
    str — fused caption
    """
    prompt = CAPTION_FUSION_PROMPT.format(
        blip2_caption=blip2_caption,
        llava_caption=llava_caption,
    )
    output = llm_pipeline(prompt, max_new_tokens=128)[0]["generated_text"]
    # Strip echoed prompt
    if "Unified caption:" in output:
        output = output.split("Unified caption:")[-1].strip()
    return output
