"""
Report exporter — generates Markdown, JSON, and PDF reports.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from fpdf import FPDF  # type: ignore


REPORT_DIR = Path("/a/mm/data/reports")


class ReportExporter:
    """Exports MIRA results to multiple formats."""

    def __init__(self, config: dict) -> None:
        self.formats: list[str] = config.get("formats", ["markdown", "json", "pdf"])
        self.output_dir = Path(config.get("output_dir", str(REPORT_DIR)))
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export(self, results: dict, run_id: str) -> dict[str, str]:
        """
        Export results in all configured formats.

        Returns
        -------
        dict mapping format -> output file path
        """
        exported: dict[str, str] = {}
        if "json" in self.formats:
            exported["json"] = self._export_json(results, run_id)
        if "markdown" in self.formats:
            exported["markdown"] = self._export_markdown(results, run_id)
        if "pdf" in self.formats:
            exported["pdf"] = self._export_pdf(results, run_id)
        return exported

    # ------------------------------------------------------------------

    def _export_json(self, results: dict, run_id: str) -> str:
        out = self.output_dir / f"{run_id}_report.json"
        out.write_text(json.dumps(results, indent=2, default=str))
        print(f"[ReportExporter] JSON → {out}")
        return str(out)

    def _export_markdown(self, results: dict, run_id: str) -> str:
        out = self.output_dir / f"{run_id}_report.md"
        lines = [
            f"# MIRA Report — {run_id}",
            f"Generated: {datetime.utcnow().isoformat()}Z\n",
        ]
        for img_report in results.get("image_reports", []):
            lines.append(img_report)
            lines.append("\n---\n")

        cross = results.get("cross_image_summary", {})
        if cross:
            lines.append("## Cross-Image Summary")
            lines.append(f"- **Common objects:** {', '.join(cross.get('common_objects', []))}")
            lines.append(f"- **Most anomalous image:** {cross.get('most_anomalous', 'N/A')}")
            lines.append(f"- **Anomaly (normal-condition CLIP score):** {cross.get('anomaly_score', 0):.4f}")

        out.write_text("\n".join(lines))
        print(f"[ReportExporter] Markdown → {out}")
        return str(out)

    def _export_pdf(self, results: dict, run_id: str) -> str:
        out = self.output_dir / f"{run_id}_report.pdf"
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=16)
        pdf.cell(0, 10, f"MIRA Report — {run_id}", ln=True)
        pdf.set_font("Helvetica", size=10)
        pdf.cell(0, 8, f"Generated: {datetime.utcnow().isoformat()}Z", ln=True)
        pdf.ln(4)

        for img_report in results.get("image_reports", []):
            pdf.set_font("Helvetica", size=9)
            # fpdf2 multi_cell handles long text
            safe_text = img_report.encode("latin-1", errors="replace").decode("latin-1")
            pdf.multi_cell(0, 5, safe_text)
            pdf.ln(3)

        pdf.output(str(out))
        print(f"[ReportExporter] PDF → {out}")
        return str(out)
