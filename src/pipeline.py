"""
MIRA Pipeline — orchestrates the full CV + reasoning + report workflow.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

import yaml
from tqdm import tqdm  # type: ignore

from src.context_builder import build_context
from src.cross_image_reasoner import reason_across_images
from src.agent.agent import MIRAAgent
from src.report_exporter import ReportExporter


CONFIG_PATH = Path(__file__).parent.parent / "configs" / "default.yaml"
RESULTS_DIR = Path("/a/mm/data/reports")


class MIRAPipeline:
    """End-to-end MIRA pipeline."""

    def __init__(self, config_path: str | Path = CONFIG_PATH) -> None:
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        print("[MIRAPipeline] Initialising agent…")
        self.agent = MIRAAgent(self.config["agent"])
        self.exporter = ReportExporter(self.config["report"])
        print("[MIRAPipeline] Ready ✅")

    # ------------------------------------------------------------------

    def run(self, image_paths: list[str]) -> dict:
        """
        Run the full MIRA pipeline on a list of images.

        Parameters
        ----------
        image_paths : list[str]
            Absolute paths to input images.

        Returns
        -------
        dict with keys: run_id, image_reports, cross_image_summary, exported_files
        """
        run_id = f"mira_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        print(f"\n[MIRAPipeline] Run ID: {run_id}")
        print(f"[MIRAPipeline] Processing {len(image_paths)} image(s)…\n")

        contexts: list[dict] = []
        image_reports: list[str] = []

        for img_path in tqdm(image_paths, desc="Analysing images"):
            print(f"\n  → {img_path}")
            ctx = build_context(img_path, self.config)
            contexts.append(ctx)
            report_md = self.agent.analyse_image(ctx)
            image_reports.append(report_md)

        print("\n[MIRAPipeline] Cross-image reasoning…")
        cross_summary = reason_across_images(contexts)

        results = {
            "run_id": run_id,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "n_images": len(image_paths),
            "image_reports": image_reports,
            "cross_image_summary": cross_summary,
            "contexts": contexts,
        }

        print("[MIRAPipeline] Exporting reports…")
        exported = self.exporter.export(results, run_id)
        results["exported_files"] = exported

        print(f"\n[MIRAPipeline] Done! Reports saved to {RESULTS_DIR}")
        return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the MIRA pipeline")
    parser.add_argument(
        "--images", nargs="+", required=True,
        help="Paths to input images",
    )
    parser.add_argument(
        "--config", default=str(CONFIG_PATH),
        help="Path to YAML config file",
    )
    args = parser.parse_args()

    pipeline = MIRAPipeline(config_path=args.config)
    pipeline.run(args.images)
