#!/usr/bin/env python3
"""Evaluate a trained checkpoint and persist its metrics as JSON."""

import argparse
import json
from datetime import datetime, timezone

from ultralytics import YOLO

from roadsense.config import load_config, project_path


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--data", default=cfg["data"], help="Dataset YAML (default from config)")
    parser.add_argument("--device", default=cfg["device"])
    args = parser.parse_args()
    dataset_path = project_path(args.data)
    if not dataset_path.is_file():
        parser.error(f"Dataset config not found: {dataset_path}")
    model = YOLO(args.weights)
    options = {"data": str(dataset_path), "split": args.split, "imgsz": cfg["imgsz"], "plots": True}
    if args.device.lower() != "auto":
        options["device"] = args.device
    metrics = model.val(**options)
    box = metrics.box
    speed = getattr(metrics, "speed", {}) or {}
    names = getattr(metrics, "names", {}) or {}
    per_class = {}
    for index, class_id in enumerate(getattr(box, "ap_class_index", [])):
        class_name = names.get(int(class_id), str(class_id))
        per_class[class_name] = {
            "precision": float(box.p[index]),
            "recall": float(box.r[index]),
            "map50": float(box.ap50[index]),
            "map50_95": float(box.ap[index]),
        }
    output = {
        "name": args.name,
        "weights": str(project_path(args.weights).resolve()),
        "dataset": str(dataset_path.resolve()),
        "split": args.split,
        "imgsz": cfg["imgsz"],
        "device": args.device,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "per_class": per_class,
        "inference_ms_per_image": float(speed.get("inference", 0.0)),
        "preprocess_ms_per_image": float(speed.get("preprocess", 0.0)),
        "postprocess_ms_per_image": float(speed.get("postprocess", 0.0)),
    }
    out_dir = project_path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{args.name}_metrics.json"
    target.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
