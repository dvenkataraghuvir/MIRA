"""
Evaluation runner — loads predictions/references and computes all metrics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.metrics import compute_all_metrics


def load_jsonl(path: str) -> list[dict]:
    """Load a JSONL file (one JSON object per line)."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def run_eval(predictions_path: str, references_path: str, output_path: str) -> None:
    """
    Evaluate MIRA outputs against references.

    Parameters
    ----------
    predictions_path : str — path to predictions JSONL
        Each record: {"image": "...", "caption": "...", "detections": [...]}
    references_path  : str — path to references JSONL
        Each record: {"image": "...", "caption": "..."}
    output_path      : str — where to save the metrics JSON
    """
    preds = load_jsonl(predictions_path)
    refs = load_jsonl(references_path)

    assert len(preds) == len(refs), (
        f"Mismatch: {len(preds)} predictions vs {len(refs)} references"
    )

    pred_captions = [p["caption"] for p in preds]
    ref_captions = [r["caption"] for r in refs]
    detections = [p.get("detections", []) for p in preds]

    print(f"[Eval] Computing metrics for {len(preds)} samples…")
    metrics = compute_all_metrics(pred_captions, ref_captions, detections)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))

    print(f"\n[Eval] Results:")
    print(f"  BERTScore mean F1      : {metrics['bertscore']['mean_f1']:.4f}")
    print(f"  ROUGE-L                : {metrics['rouge'].get('rougeL', 'N/A')}")
    print(f"  Mean hallucination rate: {metrics['mean_hallucination_rate']:.4f}")
    print(f"\n[Eval] Full metrics saved → {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MIRA evaluation")
    parser.add_argument("--predictions", required=True, help="Path to predictions JSONL")
    parser.add_argument("--references", required=True, help="Path to references JSONL")
    parser.add_argument(
        "--output", default="/a/mm/data/reports/eval_metrics.json",
        help="Output path for metrics JSON",
    )
    args = parser.parse_args()
    run_eval(args.predictions, args.references, args.output)
