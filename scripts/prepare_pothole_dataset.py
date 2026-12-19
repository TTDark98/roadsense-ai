#!/usr/bin/env python3
"""Build a single-class (pothole / D40) YOLO dataset from RDD2022 India + extra YOLO pothole datasets."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml

POTHOLE_SOURCE_CLASS_ID = "3"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--extra",
        nargs="*",
        type=Path,
        default=[
            Path("data/raw_pothole_hf/pothole.v1i.yolov4pytorch"),
            Path("data/raw_mwpd/MWPD"),
        ],
    )
    parser.add_argument("--output", type=Path, default=Path("data/pothole"))
    parser.add_argument("--neg-ratio", type=float, default=0.11, help="RDD road negative-to-positive ratio in train")
    parser.add_argument("--coco-neg", type=Path, default=Path("data/raw_neg_coco"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def collect_rdd_split(
    raw: Path, split: str
) -> tuple[list[tuple[Path, list[str]]], list[tuple[Path, list[str]]], list[tuple[Path, list[str]]]]:
    """Partition an RDD2022 split into pothole-positive, crack-only hard negative, and clean negative records."""
    images_dir = raw / split / "images"
    labels_dir = raw / split / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise SystemExit(f"Missing {split}/images or {split}/labels under {raw}")

    image_by_stem = {
        p.stem: p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    }
    positives: list[tuple[Path, list[str]]] = []
    crack_negatives: list[tuple[Path, list[str]]] = []
    clean_negatives: list[tuple[Path, list[str]]] = []

    for label_path in sorted(labels_dir.glob("*.txt")):
        img_path = image_by_stem.get(label_path.stem)
        if img_path is None:
            continue
        pothole_lines: list[str] = []
        has_other_damage = False
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            if parts[0] == POTHOLE_SOURCE_CLASS_ID:
                pothole_lines.append(f"0 {' '.join(parts[1:])}")
            else:
                has_other_damage = True

        if pothole_lines:
            positives.append((img_path, pothole_lines))
        elif has_other_damage:
            crack_negatives.append((img_path, []))
        else:
            clean_negatives.append((img_path, []))

    return positives, crack_negatives, clean_negatives


def collect_extra_split(extra: Path, split: str) -> list[tuple[Path, list[str]]]:
    """Collect single-class YOLO pothole pairs from an extra pothole dataset."""
    images_dir = extra / split / "images"
    labels_dir = extra / split / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        return []

    image_by_stem = {
        p.stem: p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    }
    items: list[tuple[Path, list[str]]] = []
    for label_path in sorted(labels_dir.glob("*.txt")):
        img_path = image_by_stem.get(label_path.stem)
        if img_path is None:
            continue
        valid_lines: list[str] = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cx, cy, bw, bh = (float(v) for v in parts[1:])
            except ValueError:
                continue
            if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0:
                valid_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        if valid_lines:
            items.append((img_path, valid_lines))
    return items


def write_split(output: Path, split: str, items: list[tuple[Path, list[str]]]) -> tuple[int, int]:
    img_out = output / "images" / split
    lbl_out = output / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    boxes = 0
    for idx, (img_path, lines) in enumerate(items):
        dest_img = img_out / img_path.name
        stem = img_path.stem
        if dest_img.exists():
            stem = f"{img_path.stem}_{idx}"
            dest_img = img_out / f"{stem}{img_path.suffix}"
        shutil.copy2(img_path, dest_img)
        (lbl_out / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        boxes += len(lines)
    return len(items), boxes


def main() -> None:
    args = parse_args()
    raw = args.raw.expanduser().resolve()
    coco_neg = args.coco_neg.expanduser().resolve() if args.coco_neg else None
    extras = [p.expanduser().resolve() for p in (args.extra or []) if p.expanduser().is_dir()]
    output = args.output.expanduser().resolve()
    rng = random.Random(args.seed)

    if output.exists():
        shutil.rmtree(output)

    summary: dict[str, dict] = {}
    for split in ("train", "val", "test"):
        positives, crack_negs, clean_negs = collect_rdd_split(raw, split)
        extra_split = "valid" if split == "val" else split
        extra_items: list[tuple[Path, list[str]]] = []
        if split != "test":
            for extra_dir in extras:
                extra_items.extend(collect_extra_split(extra_dir, extra_split))

        coco_items: list[tuple[Path, list[str]]] = []
        if coco_neg and split != "test":
            coco_dir = coco_neg / split / "images"
            if coco_dir.is_dir():
                coco_items = [
                    (p, [])
                    for p in sorted(coco_dir.iterdir())
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                ]

        if split == "train":
            all_pos = positives + extra_items
            neg_target = int(round(len(all_pos) * args.neg_ratio))
            half = neg_target // 2
            rng.shuffle(crack_negs)
            rng.shuffle(clean_negs)
            picked_cracks = crack_negs[:half]
            picked_clean = clean_negs[: neg_target - len(picked_cracks)]
            selected = all_pos + picked_cracks + picked_clean + coco_items
            rng.shuffle(selected)
            pos_count = len(all_pos)
        elif split == "val":
            all_pos = positives + extra_items
            rng.shuffle(crack_negs)
            rng.shuffle(clean_negs)
            picked_negs = crack_negs[:100] + clean_negs[:100]
            selected = all_pos + picked_negs + coco_items
            pos_count = len(all_pos)
        else:
            selected = positives + crack_negs + clean_negs
            pos_count = len(positives)

        n_imgs, n_boxes = write_split(output, split, selected)
        summary[split] = {
            "images": n_imgs,
            "pothole_images": pos_count,
            "extra_images": len(extra_items),
            "negative_images": n_imgs - pos_count,
            "pothole_instances": n_boxes,
        }

    dataset_yaml = {
        "path": str(output),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "pothole"},
    }
    (output / "pothole.yaml").write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(raw),
        "extras": [str(p) for p in extras],
        "seed": args.seed,
        "neg_ratio": args.neg_ratio,
        "splits": summary,
    }
    reports = Path(__file__).resolve().parents[1] / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "pothole_dataset_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print(f"Prepared combined pothole dataset at {output}")
    for split, stats in summary.items():
        print(f"  {split}: {stats}")


if __name__ == "__main__":
    main()
