"""Dataset conversion helpers."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from robotic_vacuum_ai.data.annotation import YoloAnnotation, write_yolo_label_file
from robotic_vacuum_ai.utils.schemas import BoundingBox


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(slots=True)
class ConversionStats:
    images_seen: int = 0
    images_exported: int = 0
    annotations_exported: int = 0
    annotations_skipped: int = 0


def _link_or_copy(source: Path, destination: Path, symlink: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    if symlink:
        destination.symlink_to(source.resolve())
    else:
        shutil.copy2(source, destination)


def convert_coco_to_yolo(
    annotations_path: str | Path,
    images_root: str | Path,
    output_images_dir: str | Path,
    output_labels_dir: str | Path,
    source_to_target_label: dict[str, str],
    target_label_to_id: dict[str, int],
    source_prefix: str,
    symlink_images: bool = True,
) -> ConversionStats:
    annotations_file = Path(annotations_path)
    images_dir = Path(images_root)
    out_images = Path(output_images_dir)
    out_labels = Path(output_labels_dir)

    with annotations_file.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    categories = {item["id"]: item["name"] for item in payload.get("categories", [])}
    annotations_by_image: dict[int, list[dict[str, object]]] = defaultdict(list)
    for annotation in payload.get("annotations", []):
        annotations_by_image[int(annotation["image_id"])].append(annotation)

    stats = ConversionStats()
    for image_info in payload.get("images", []):
        stats.images_seen += 1
        source_image = images_dir / image_info["file_name"]
        if source_image.suffix.lower() not in IMAGE_SUFFIXES or not source_image.exists():
            continue

        target_name = f"{source_prefix}_{Path(image_info['file_name']).name}"
        _link_or_copy(source_image, out_images / target_name, symlink=symlink_images)

        image_width = int(image_info["width"])
        image_height = int(image_info["height"])
        exported_annotations: list[YoloAnnotation] = []
        for annotation in annotations_by_image.get(int(image_info["id"]), []):
            source_label = categories.get(int(annotation["category_id"]))
            if source_label is None:
                stats.annotations_skipped += 1
                continue
            target_label = source_to_target_label.get(source_label)
            if target_label is None:
                stats.annotations_skipped += 1
                continue

            bbox_x, bbox_y, bbox_w, bbox_h = annotation["bbox"]
            bbox = BoundingBox(
                x1=float(bbox_x),
                y1=float(bbox_y),
                x2=float(bbox_x) + float(bbox_w),
                y2=float(bbox_y) + float(bbox_h),
            )
            exported_annotations.append(
                YoloAnnotation.from_bbox(
                    class_id=target_label_to_id[target_label],
                    bbox=bbox,
                    image_width=image_width,
                    image_height=image_height,
                )
            )
            stats.annotations_exported += 1

        write_yolo_label_file(
            out_labels / f"{Path(target_name).stem}.txt",
            exported_annotations,
        )
        stats.images_exported += 1

    return stats


def ingest_yolo_source(
    images_dir: str | Path,
    labels_dir: str | Path,
    output_images_dir: str | Path,
    output_labels_dir: str | Path,
    source_prefix: str,
    symlink_images: bool = True,
) -> ConversionStats:
    image_root = Path(images_dir)
    label_root = Path(labels_dir)
    out_images = Path(output_images_dir)
    out_labels = Path(output_labels_dir)

    stats = ConversionStats()
    for image_path in image_root.rglob("*"):
        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        stats.images_seen += 1
        relative_image_path = image_path.relative_to(image_root)
        flattened_stem = str(relative_image_path.with_suffix("")).replace("/", "_")
        target_image_name = f"{source_prefix}_{flattened_stem}{image_path.suffix.lower()}"
        target_stem = Path(target_image_name).stem
        label_path = label_root / relative_image_path.with_suffix(".txt")
        _link_or_copy(image_path, out_images / target_image_name, symlink=symlink_images)
        if label_path.exists():
            shutil.copy2(label_path, out_labels / f"{target_stem}.txt")
        else:
            write_yolo_label_file(out_labels / f"{target_stem}.txt", [])
        stats.images_exported += 1
    return stats
