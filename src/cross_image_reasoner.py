"""
Cross-image reasoner — finds patterns and anomalies across multiple images.
"""
from __future__ import annotations

from collections import Counter


def reason_across_images(contexts: list[dict]) -> dict:
    """
    Analyse patterns and anomalies across multiple image contexts.

    Parameters
    ----------
    contexts : list[dict]
        List of context dicts, each produced by context_builder.build_context().

    Returns
    -------
    dict with keys:
        common_objects   : list of labels present in ALL images
        unique_objects   : dict mapping image_path -> list of labels only in that image
        most_anomalous   : str — image_path with lowest 'normal condition' CLIP score
        anomaly_score    : float — CLIP score for 'normal condition' in most anomalous
        cross_image_stats: dict — label frequency table across all images
    """
    if not contexts:
        return {}

    # --- Gather per-image label sets ---
    per_image_labels: list[set[str]] = []
    image_paths: list[str] = []
    normal_scores: list[float] = []

    for ctx in contexts:
        image_paths.append(ctx.get("image_path", "unknown"))
        detections = ctx.get("detections", {}).get("detections", [])
        labels = {d["label"] for d in detections}
        per_image_labels.append(labels)

        scores = ctx.get("classification", {}).get("scores", {})
        normal_score = scores.get("normal condition", 0.0)
        normal_scores.append(normal_score)

    # --- Common objects (present in every image) ---
    if per_image_labels:
        common_objects = sorted(set.intersection(*per_image_labels))
    else:
        common_objects = []

    # --- Unique objects per image ---
    unique_objects: dict[str, list[str]] = {}
    all_labels = set.union(*per_image_labels) if per_image_labels else set()
    for path, labels in zip(image_paths, per_image_labels):
        others = all_labels - labels
        unique = sorted(labels - set.union(*[
            s for s in per_image_labels if s is not labels
        ])) if len(per_image_labels) > 1 else sorted(labels)
        unique_objects[path] = unique

    # --- Most anomalous image (lowest 'normal condition' score) ---
    min_idx = normal_scores.index(min(normal_scores))
    most_anomalous = image_paths[min_idx]
    anomaly_score = normal_scores[min_idx]

    # --- Label frequency table ---
    label_counter: Counter = Counter()
    for labels in per_image_labels:
        label_counter.update(labels)
    cross_image_stats = dict(label_counter.most_common())

    return {
        "common_objects": common_objects,
        "unique_objects": unique_objects,
        "most_anomalous": most_anomalous,
        "anomaly_score": round(anomaly_score, 6),
        "cross_image_stats": cross_image_stats,
        "n_images": len(contexts),
    }
