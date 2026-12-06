#!/usr/bin/env python3
"""Build a small YOLO detection dataset from RDD2022 annotations.

Two source layouts are supported:

* ``voc`` — the official archive layout: ``train/images/*.jpg`` plus
  ``train/annotations/xmls/*.xml``.
* ``yolo`` — a YOLO export with ``train/images`` and ``train/labels``.

The default target is a class-balanced 20-image India mini set: 12 train,
4 validation, and 4 test images, with every split containing D00, D10,
D20, and D40. The output is intentionally tiny; it is a pipeline demo,
not a benchmark dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image

CLASS_NAMES = ["D00", "D10", "D20", "D40"]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
# Rarest first: used to avoid spending a rare-class image on a common class.
CLASS_RARITY = {"D10": 0, "D40": 1, "D20": 2, "D00": 3}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class ImageRecord:
    country: str
    annotation_path: Path
    image_path: Path
    width: int
    height: int
    label_lines: list[str] = field(default_factory=list)
    instances: Counter = field(default_factory=Counter)
    invalid_boxes: int = 0
    clipped_boxes: int = 0

    @property
    def key(self) -> str:
        return f"{self.country}:{self.image_path.stem}"

    @property
    def classes(self) -> set[str]:
        return set(self.instances)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path, help="Extracted source dataset root")
    parser.add_argument("--archive", type=Path, help="Optional source zip for checksum/audit")
    parser.add_argument("--format", choices=("auto", "voc", "yolo"), default="auto")
    parser.add_argument("--split", default="train", help="Source split to read (default: train)")
    parser.add_argument("--countries", nargs="+", default=["India"])
    parser.add_argument("--output", type=Path, default=Path("data/rdd2022"))
    parser.add_argument("--max-images", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-frac", type=float, default=0.6)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--test-frac", type=float, default=0.2)
    args = parser.parse_args()
    if args.max_images < 4:
        parser.error("--max-images must be at least 4 so all four classes can appear")
    fractions = args.train_frac + args.val_frac + args.test_frac
    if abs(fractions - 1.0) > 1e-6:
        parser.error("--train-frac, --val-frac, and --test-frac must sum to 1")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_images(raw: Path, country: str, split: str) -> dict[str, Path]:
    images: dict[str, Path] = {}
    for path in raw.rglob("*"):
        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_SUFFIXES
            and country in path.parts
            and split in path.parts
            and "images" in path.parts
        ):
            images.setdefault(path.stem, path)
    return images


def find_source_dir(raw: Path, split: str, kind: str) -> Path | None:
    direct = raw / split / kind
    if direct.is_dir():
        return direct
    matches = [path for path in raw.rglob(kind) if path.is_dir() and path.parent.name == split]
    return matches[0] if matches else None


def parse_voc(
    xml_path: Path, image_path: Path, country: str, excluded: Counter
) -> ImageRecord | None:
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        print(f"WARNING: cannot parse {xml_path}: {exc}")
        return None

    size = root.find("size")
    try:
        width = int(float(size.findtext("width", "0")))
        height = int(float(size.findtext("height", "0")))
    except (AttributeError, TypeError, ValueError):
        width = height = 0
    if width <= 0 or height <= 0:
        print(f"WARNING: invalid image size in {xml_path}")
        return None

    record = ImageRecord(country=country, annotation_path=xml_path, image_path=image_path, width=width, height=height)
    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip().upper()
        if raw_name not in CLASS_TO_ID:
            if raw_name:
                excluded[raw_name] += 1
            continue
        box = obj.find("bndbox")
        if box is None:
            record.invalid_boxes += 1
            continue
        try:
            x1 = float(box.findtext("xmin", ""))
            y1 = float(box.findtext("ymin", ""))
            x2 = float(box.findtext("xmax", ""))
            y2 = float(box.findtext("ymax", ""))
        except (TypeError, ValueError):
            record.invalid_boxes += 1
            continue
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
            record.invalid_boxes += 1
            continue
        if x2 <= x1 or y2 <= y1:
            record.invalid_boxes += 1
            continue

        clipped = (x1, y1, x2, y2)
        x1, y1 = max(0.0, min(float(width), x1)), max(0.0, min(float(height), y1))
        x2, y2 = max(0.0, min(float(width), x2)), max(0.0, min(float(height), y2))
        if (x1, y1, x2, y2) != clipped:
            record.clipped_boxes += 1
        if x2 <= x1 or y2 <= y1:
            record.invalid_boxes += 1
            continue

        center_x = (x1 + x2) / 2.0 / width
        center_y = (y1 + y2) / 2.0 / height
        box_width = (x2 - x1) / width
        box_height = (y2 - y1) / height
        if not (0.0 < box_width <= 1.0 and 0.0 < box_height <= 1.0):
            record.invalid_boxes += 1
            continue

        class_id = CLASS_TO_ID[raw_name]
        record.instances[raw_name] += 1
        record.label_lines.append(
            f"{class_id} {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}"
        )
    return record


def load_voc(raw: Path, countries: list[str], excluded: Counter) -> tuple[list[ImageRecord], dict]:
    xml_files: list[Path] = []
    for path in raw.rglob("*"):
        if (
            path.is_file()
            and path.suffix.lower() == ".xml"
            and "train" in path.parts
            and "annotations" in path.parts
            and any(country in path.parts for country in countries)
        ):
            xml_files.append(path)
    print(f"Found {len(xml_files)} training XML files for {', '.join(countries)}")
    if not xml_files:
        raise SystemExit("No training XML files found. Check --raw and --countries.")

    records: list[ImageRecord] = []
    missing_images: list[str] = []
    unparsable: list[str] = []
    image_cache: dict[str, dict[str, Path]] = {}
    for xml_path in sorted(xml_files):
        country = next((c for c in countries if c in xml_path.parts), countries[0])
        if country not in image_cache:
            image_cache[country] = find_images(raw, country, "train")
        image_path = image_cache[country].get(xml_path.stem)
        if image_path is None:
            missing_images.append(str(xml_path))
            continue
        record = parse_voc(xml_path, image_path, country, excluded)
        if record is None:
            unparsable.append(str(xml_path))
            continue
        records.append(record)
    return records, {
        "format": "voc",
        "annotation_files": len(xml_files),
        "missing_images": missing_images,
        "unparsable": unparsable,
        "class_names": {index: name for index, name in enumerate(CLASS_NAMES)},
    }


def class_code(class_id: int, names: dict) -> str:
    name = str(names.get(class_id, names.get(str(class_id), ""))).strip()
    if name in CLASS_TO_ID:
        return name
    prefix = name[:3].upper()
    if prefix in CLASS_TO_ID:
        return prefix
    if 0 <= class_id < len(CLASS_NAMES):
        return CLASS_NAMES[class_id]
    return ""


def load_yolo(
    raw: Path, split: str, country: str, excluded: Counter
) -> tuple[list[ImageRecord], dict]:
    images_dir = find_source_dir(raw, split, "images")
    labels_dir = find_source_dir(raw, split, "labels")
    if images_dir is None or labels_dir is None:
        raise SystemExit(f"Could not find {split}/images and {split}/labels under {raw}")

    names: dict = {}
    data_yaml = raw / "data.yaml"
    if data_yaml.is_file():
        loaded = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        raw_names = loaded.get("names", {})
        if isinstance(raw_names, list):
            names = {index: value for index, value in enumerate(raw_names)}
        elif isinstance(raw_names, dict):
            names = {int(key): value for key, value in raw_names.items()}
    if not names:
        names = {index: name for index, name in enumerate(CLASS_NAMES)}

    image_by_stem = {
        path.stem: path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    label_files = sorted(labels_dir.glob("*.txt"))
    print(f"Found {len(label_files)} label files in {labels_dir}")
    if not label_files:
        raise SystemExit(f"No label files found in {labels_dir}")

    records: list[ImageRecord] = []
    missing_images: list[str] = []
    invalid_lines = 0
    for label_path in label_files:
        image_path = image_by_stem.get(label_path.stem)
        if image_path is None:
            missing_images.append(str(label_path))
            continue
        record = ImageRecord(country=country, annotation_path=label_path, image_path=image_path, width=0, height=0)
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                invalid_lines += 1
                continue
            try:
                class_id = int(float(parts[0]))
                center_x, center_y, box_width, box_height = (float(value) for value in parts[1:])
            except ValueError:
                invalid_lines += 1
                continue
            if not all(math.isfinite(value) for value in (center_x, center_y, box_width, box_height)):
                invalid_lines += 1
                continue
            if not (0.0 <= center_x <= 1.0 and 0.0 <= center_y <= 1.0):
                invalid_lines += 1
                continue
            if not (0.0 < box_width <= 1.0 and 0.0 < box_height <= 1.0):
                invalid_lines += 1
                continue
            code = class_code(class_id, names)
            if code not in CLASS_TO_ID:
                excluded[str(class_id)] += 1
                continue
            record.instances[code] += 1
            record.label_lines.append(
                f"{CLASS_TO_ID[code]} {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}"
            )
        records.append(record)
    return records, {
        "format": "yolo",
        "annotation_files": len(label_files),
        "missing_images": missing_images,
        "unparsable": [],
        "invalid_lines": invalid_lines,
        "class_names": names,
        "data_yaml": str(data_yaml) if data_yaml.is_file() else None,
    }


def split_counts(total: int, train_frac: float, val_frac: float, test_frac: float) -> list[str]:
    if total <= 0:
        return []
    if total == 1:
        return ["train"]
    if total == 2:
        return ["train", "val"]
    n_val = max(1, round(total * val_frac))
    n_test = max(1, round(total * test_frac))
    n_train = total - n_val - n_test
    if n_train < 1:
        n_train, n_val, n_test = 1, 1, total - 2
    return ["train"] * n_train + ["val"] * n_val + ["test"] * n_test


def select_balanced(
    records: list[ImageRecord], max_images: int, rng: random.Random
) -> tuple[list[tuple[ImageRecord, str]], dict[str, int]]:
    """Pick class-balanced records, processing rare classes first."""
    per_class = {name: max_images // 4 for name in CLASS_NAMES}
    for index in range(max_images % 4):
        per_class[CLASS_NAMES[index]] += 1

    selected: list[tuple[ImageRecord, str]] = []
    used: set[str] = set()
    warnings: list[str] = []
    for class_name in sorted(CLASS_NAMES, key=lambda name: CLASS_RARITY[name]):
        quota = per_class[class_name]
        candidates = [r for r in records if class_name in r.classes and r.key not in used]
        rng.shuffle(candidates)
        candidates.sort(key=lambda r: 0 if min(r.classes, key=CLASS_RARITY.get) == class_name else 1)
        picked = candidates[:quota]
        if len(picked) < quota:
            warnings.append(f"only {len(picked)} of {quota} requested {class_name} images found")
        for record in picked:
            selected.append((record, class_name))
            used.add(record.key)
    for warning in warnings:
        print(f"WARNING: {warning}")
    return selected, per_class


def detect_format(raw: Path, split: str) -> str:
    has_voc = any(
        path.suffix.lower() == ".xml" and "annotations" in path.parts for path in raw.rglob("*")
    )
    if has_voc:
        return "voc"
    if (raw / split / "labels").is_dir() or any(
        path.is_dir() and path.name == "labels" and path.parent.name == split for path in raw.rglob("labels")
    ):
        return "yolo"
    raise SystemExit(f"Could not detect a VOC or YOLO layout under {raw}")


def main() -> None:
    args = parse_args()
    raw = args.raw.expanduser().resolve()
    if not raw.is_dir():
        raise SystemExit(f"Raw dataset directory not found: {raw}")

    rng = random.Random(args.seed)
    excluded_labels: Counter = Counter()
    source_format = detect_format(raw, args.split) if args.format == "auto" else args.format
    if source_format == "voc":
        records, source_stats = load_voc(raw, args.countries, excluded_labels)
        country = args.countries[0]
    else:
        country = args.countries[0] if args.countries else "India"
        records, source_stats = load_yolo(raw, args.split, country, excluded_labels)

    if not records:
        raise SystemExit("No usable image/annotation pairs found.")

    all_labels = Counter()
    for record in records:
        all_labels.update(record.instances)

    labeled = [record for record in records if record.classes]
    selected, per_class = select_balanced(labeled, args.max_images, rng)
    if len(selected) < args.max_images:
        print(f"WARNING: selected {len(selected)} images, requested {args.max_images}")

    # Assign splits per target class so every split sees every class.
    by_class: dict[str, list[ImageRecord]] = {name: [] for name in CLASS_NAMES}
    for record, target in selected:
        by_class[target].append(record)
    split_of: dict[str, str] = {}
    for class_name, class_records in by_class.items():
        rng.shuffle(class_records)
        assignments = split_counts(
            len(class_records), args.train_frac, args.val_frac, args.test_frac
        )
        for record, split in zip(class_records, assignments):
            split_of[record.key] = split

    output = args.output.expanduser().resolve()
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    selected_rows: list[dict] = []
    dimension_mismatches: list[dict] = []
    split_summary = {
        split: {"images": 0, "instances": Counter(), "images_with_class": Counter()}
        for split in ("train", "val", "test")
    }
    for record, target in selected:
        split = split_of[record.key]
        prefix = "" if record.image_path.stem.lower().startswith(record.country.lower()) else f"{record.country}_"
        destination_stem = f"{prefix}{record.image_path.stem}"
        destination_image = output / "images" / split / f"{destination_stem}{record.image_path.suffix.lower()}"
        destination_label = output / "labels" / split / f"{destination_stem}.txt"
        with Image.open(record.image_path) as decoded:
            actual_size = decoded.size
        if record.width > 0 and actual_size != (record.width, record.height):
            dimension_mismatches.append(
                {
                    "image": str(record.image_path),
                    "annotation": [record.width, record.height],
                    "actual": list(actual_size),
                }
            )
        shutil.copy2(record.image_path, destination_image)
        destination_label.write_text("\n".join(record.label_lines), encoding="utf-8")

        split_summary[split]["images"] += 1
        split_summary[split]["instances"].update(record.instances)
        for class_name in record.classes:
            split_summary[split]["images_with_class"][class_name] += 1
        selected_rows.append(
            {
                "source_annotation": str(record.annotation_path),
                "source_image": str(record.image_path),
                "output_image": str(destination_image.relative_to(output)),
                "split": split,
                "target_class": target,
                "classes": sorted(record.classes),
                "instances": dict(sorted(record.instances.items())),
                "image_size": list(actual_size),
            }
        )

    dataset_yaml = {
        "path": str(output),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: name for index, name in enumerate(CLASS_NAMES)},
    }
    (output / "rdd2022.yaml").write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")

    archive_sha256 = None
    if args.archive:
        archive = args.archive.expanduser().resolve()
        if archive.is_file():
            archive_sha256 = sha256_file(archive)
        else:
            print(f"WARNING: archive not found for checksum: {archive}")

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "raw": str(raw),
            "format": source_format,
            "archive": str(args.archive.expanduser().resolve()) if args.archive else None,
            "archive_sha256": archive_sha256,
            "countries": args.countries,
            "split": args.split,
            **source_stats,
        },
        "sample": {
            "max_images": args.max_images,
            "seed": args.seed,
            "split_fractions": {
                "train": args.train_frac,
                "val": args.val_frac,
                "test": args.test_frac,
            },
            "requested_per_class": per_class,
            "selection_rule": "class-balanced; rare classes selected first; splits per class",
        },
        "class_order": CLASS_NAMES,
        "totals": {
            "annotation_files": source_stats["annotation_files"],
            "paired_images": len(records),
            "negative_images": sum(1 for record in records if not record.classes),
            "selected_images": len(selected),
            "missing_images": len(source_stats["missing_images"]),
            "unparsable": len(source_stats["unparsable"]),
            "invalid_boxes": sum(record.invalid_boxes for record in records),
            "clipped_boxes": sum(record.clipped_boxes for record in records),
            "excluded_labels": dict(sorted(excluded_labels.items())),
            "instances": dict(sorted(all_labels.items())),
            "dimension_mismatches": dimension_mismatches,
        },
        "splits": {
            split: {
                "images": summary["images"],
                "instances": dict(sorted(summary["instances"].items())),
                "images_with_class": dict(sorted(summary["images_with_class"].items())),
            }
            for split, summary in split_summary.items()
        },
        "selected": selected_rows,
        "missing_image_examples": source_stats["missing_images"][:10],
        "unparsable_examples": source_stats["unparsable"][:10],
    }
    reports = Path(__file__).resolve().parents[1] / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "dataset_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print(f"Prepared {len(selected)} images at {output}")
    for split, summary in split_summary.items():
        print(f"  {split}: {summary['images']} images, instances {dict(sorted(summary['instances'].items()))}")
    print(f"Audit: {reports / 'dataset_audit.json'}")


if __name__ == "__main__":
    main()
