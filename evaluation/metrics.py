"""
Evaluation metrics — BERTScore, ROUGE, and hallucination rate.
"""
from __future__ import annotations

from typing import Union


def compute_bertscore(
    predictions: list[str],
    references: list[str],
    lang: str = "en",
) -> dict:
    """
    Compute BERTScore F1 between predictions and references.

    Returns
    -------
    dict with keys: precision, recall, f1 (each a list of floats), mean_f1
    """
    from bert_score import score as bert_score_fn  # type: ignore

    P, R, F1 = bert_score_fn(predictions, references, lang=lang, verbose=False)
    return {
        "precision": P.tolist(),
        "recall": R.tolist(),
        "f1": F1.tolist(),
        "mean_f1": round(float(F1.mean()), 4),
    }


def compute_rouge(
    predictions: list[str],
    references: list[str],
) -> dict:
    """
    Compute ROUGE-1, ROUGE-2, and ROUGE-L scores.

    Returns
    -------
    dict mapping rouge_type -> {precision, recall, fmeasure}
    """
    import evaluate  # type: ignore

    rouge = evaluate.load("rouge")
    results = rouge.compute(predictions=predictions, references=references)
    return {k: round(float(v), 4) for k, v in results.items()}


def compute_hallucination_rate(
    caption: str,
    detections: list[dict],
) -> float:
    """
    Estimate hallucination rate as the fraction of nouns in the caption
    that cannot be matched to any detected object label.

    Parameters
    ----------
    caption    : str — generated caption / report text
    detections : list of dicts with key 'label'

    Returns
    -------
    float in [0, 1] — 0 = no hallucination, 1 = fully hallucinated
    """
    import re

    detected_labels = {d["label"].lower() for d in detections}
    words = set(re.findall(r"\b[a-z]{3,}\b", caption.lower()))

    # Simple heuristic: treat long words not in detected labels as potential hallucinations
    # A production version would use NLP NER for noun extraction
    stop_words = {
        "the", "and", "for", "are", "was", "has", "have", "been",
        "with", "from", "that", "this", "their", "there", "which",
        "visible", "image", "shows", "appears", "condition", "any",
    }
    candidate_words = words - stop_words

    if not candidate_words:
        return 0.0

    unmatched = sum(
        1 for w in candidate_words
        if not any(w in label or label in w for label in detected_labels)
    )
    return round(unmatched / len(candidate_words), 4)


def compute_all_metrics(
    predictions: list[str],
    references: list[str],
    detections: list[list[dict]],
) -> dict:
    """
    Compute all metrics in one call.

    Parameters
    ----------
    predictions : list of generated captions
    references  : list of reference captions
    detections  : list of detection result lists (one per prediction)

    Returns
    -------
    dict with keys: bertscore, rouge, hallucination_rates, mean_hallucination_rate
    """
    bert = compute_bertscore(predictions, references)
    rouge = compute_rouge(predictions, references)
    hall_rates = [
        compute_hallucination_rate(pred, dets)
        for pred, dets in zip(predictions, detections)
    ]
    mean_hall = round(sum(hall_rates) / len(hall_rates), 4) if hall_rates else 0.0

    return {
        "bertscore": bert,
        "rouge": rouge,
        "hallucination_rates": hall_rates,
        "mean_hallucination_rate": mean_hall,
    }
