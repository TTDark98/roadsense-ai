#!/usr/bin/env python3
"""Train a YOLO road damage detector using the shared project defaults."""

import argparse

from ultralytics import YOLO

from roadsense.config import load_config, project_path


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Pretrained YOLO checkpoint, e.g. yolo11n.pt")
    parser.add_argument("--name", required=True, help="Unique run name")
    parser.add_argument("--data", default=cfg["data"], help="Dataset YAML (default from config)")
    parser.add_argument("--epochs", type=int, default=cfg["epochs"])
    parser.add_argument("--imgsz", type=int, default=cfg["imgsz"])
    parser.add_argument("--batch", type=int, default=cfg["batch"])
    parser.add_argument("--freeze", type=int, default=int(cfg.get("freeze", 0)), help="Freeze the first N model layers")
    parser.add_argument("--cache", choices=("none", "ram", "disk"), default=str(cfg.get("cache", "none")))
    parser.add_argument("--device", default=cfg["device"], help="auto, cpu, 0, or another CUDA device")
    args = parser.parse_args()

    dataset = project_path(args.data)
    if not dataset.is_file():
        parser.error(f"Dataset config not found at {dataset}; prepare the dataset first")
    model = YOLO(args.model)
    options = {
        "data": str(dataset), "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch,
        "seed": cfg["seed"], "workers": cfg["workers"], "patience": cfg["patience"],
        "freeze": args.freeze, "cache": False if args.cache == "none" else args.cache,
        "project": str(project_path(cfg["project"])), "name": args.name,
        "deterministic": True, "plots": True, "save": True, "exist_ok": False,
    }
    if args.device.lower() != "auto":
        options["device"] = args.device
    model.train(**options)


if __name__ == "__main__":
    main()
