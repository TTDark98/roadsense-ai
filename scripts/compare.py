#!/usr/bin/env python3
"""Create comparison CSV and a report from completed evaluation JSON files."""

import json
from pathlib import Path

import pandas as pd

from roadsense.config import project_path


def main() -> None:
    reports = project_path("reports")
    files = sorted(reports.glob("*_metrics.json")) if reports.exists() else []
    if not files:
        raise SystemExit("No evaluation metrics found. Run scripts/evaluate.py for each model first.")
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    frame = pd.DataFrame(rows)
    columns = ["name", "split", "precision", "recall", "map50", "map50_95", "inference_ms_per_image"]
    frame[[column for column in columns if column in frame]].to_csv(reports / "model_comparison.csv", index=False)

    metric_names = {
        "precision": "Precision", "recall": "Recall", "map50": "mAP@50",
        "map50_95": "mAP@50–95", "inference_ms_per_image": "Inference ms/image",
    }
    lines = ["# RoadSense AI — Evaluation Report", "", "Metrics below are loaded from completed Ultralytics evaluation runs.", ""]
    for row in rows:
        lines.extend([f"## {row['name']}", "", f"- Evaluation split: `{row['split']}`", f"- Weights: `{row['weights']}`"])
        for key, label in metric_names.items():
            if key in row:
                value = row[key]
                formatted = f"{value:.4f}" if key != "inference_ms_per_image" else f"{value:.2f} ms/image"
                lines.append(f"- {label}: {formatted}")
        lines.append("")
    lines.extend([
        "## Interpretation notes", "",
        "Compare models on the same held-out split and hardware. Review per-class metrics, PR curves, confusion matrices, and false positives / misses in the corresponding Ultralytics run directory before selecting a model.",
        "",
    ])
    (reports / "project_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {reports / 'model_comparison.csv'} and {reports / 'project_report.md'}")


if __name__ == "__main__":
    main()
