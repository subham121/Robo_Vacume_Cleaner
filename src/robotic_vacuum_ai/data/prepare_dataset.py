"""Dataset preparation entry points."""

from __future__ import annotations

import logging
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

from robotic_vacuum_ai.data.converters import convert_coco_to_yolo, ingest_yolo_source
from robotic_vacuum_ai.data.public_datasets import PublicDatasetSpec, load_public_dataset_specs
from robotic_vacuum_ai.utils.config import dump_yaml, load_yaml
from robotic_vacuum_ai.utils.paths import find_project_root


LOGGER = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(slots=True)
class PreparedDatasetSummary:
    unified_root: Path
    labels: list[str]
    included_datasets: list[str]
    skipped_datasets: list[str]


def _load_labels(labels_config_path: str | Path) -> list[str]:
    config = load_yaml(labels_config_path)
    labels = config.get("labels", [])
    if not labels:
        raise ValueError("labels.yaml must define a non-empty 'labels' list")
    return labels


def _reset_directory(directory: Path) -> None:
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)


def _copy_split_item(source: Path, destination: Path, symlink: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if symlink:
        destination.symlink_to(source.resolve())
    else:
        shutil.copy2(source, destination)


def _split_staging_set(
    staging_images_dir: Path,
    staging_labels_dir: Path,
    output_root: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    symlink_images: bool,
    seed: int = 7,
) -> None:
    if round(train_ratio + val_ratio + test_ratio, 4) != 1.0:
        raise ValueError("Train/val/test split ratios must sum to 1.0")

    pairs: list[tuple[Path, Path]] = []
    for image_path in staging_images_dir.iterdir():
        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label_path = staging_labels_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            pairs.append((image_path, label_path))

    random.Random(seed).shuffle(pairs)
    total = len(pairs)
    train_cut = int(total * train_ratio)
    val_cut = train_cut + int(total * val_ratio)
    split_map = {
        "train": pairs[:train_cut],
        "val": pairs[train_cut:val_cut],
        "test": pairs[val_cut:],
    }

    for split, samples in split_map.items():
        images_dir = output_root / "images" / split
        labels_dir = output_root / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for image_path, label_path in samples:
            _copy_split_item(image_path, images_dir / image_path.name, symlink=symlink_images)
            shutil.copy2(label_path, labels_dir / label_path.name)


def _process_dataset(
    spec: PublicDatasetSpec,
    target_label_to_id: dict[str, int],
    class_mapping: dict[str, dict[str, str]],
    staging_images_dir: Path,
    staging_labels_dir: Path,
    symlink_images: bool,
) -> bool:
    paths = spec.resolved_paths()
    source_mapping = class_mapping.get(spec.id, {})

    if spec.format == "coco":
        annotations_path = paths["annotations_path"]
        images_root = paths["images_root"]
        if annotations_path is None or images_root is None or not annotations_path.exists():
            LOGGER.warning("Skipping %s because COCO annotations are unavailable", spec.id)
            return False
        convert_coco_to_yolo(
            annotations_path=annotations_path,
            images_root=images_root,
            output_images_dir=staging_images_dir,
            output_labels_dir=staging_labels_dir,
            source_to_target_label=source_mapping,
            target_label_to_id=target_label_to_id,
            source_prefix=spec.id,
            symlink_images=symlink_images,
        )
        return True

    if spec.format == "yolo":
        local_root = paths["local_root"]
        if local_root is None or not local_root.exists():
            LOGGER.warning("Skipping %s because YOLO source root is unavailable", spec.id)
            return False
        candidate_image_dirs = [
            local_root / "images",
            local_root / "train" / "images",
        ]
        candidate_label_dirs = [
            local_root / "labels",
            local_root / "train" / "labels",
        ]
        image_dir = next((path for path in candidate_image_dirs if path.exists()), None)
        label_dir = next((path for path in candidate_label_dirs if path.exists()), None)
        if image_dir is None or label_dir is None:
            LOGGER.warning("Skipping %s because images/labels folders are missing", spec.id)
            return False
        ingest_yolo_source(
            images_dir=image_dir,
            labels_dir=label_dir,
            output_images_dir=staging_images_dir,
            output_labels_dir=staging_labels_dir,
            source_prefix=spec.id,
            symlink_images=symlink_images,
        )
        return True

    LOGGER.info(
        "Dataset %s is documented for manual robotics context usage only (format=%s)",
        spec.id,
        spec.format,
    )
    return False


def _write_ultralytics_dataset_yaml(output_root: Path, labels: list[str]) -> None:
    dump_yaml(
        output_root / "dataset.yaml",
        {
            "path": str(output_root.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {index: label for index, label in enumerate(labels)},
        },
    )


def prepare_unified_dataset(
    datasets_config_path: str | Path,
    labels_config_path: str | Path = "configs/labels.yaml",
) -> PreparedDatasetSummary:
    project_root = find_project_root()
    datasets, output_cfg = load_public_dataset_specs(datasets_config_path)
    labels = _load_labels(labels_config_path)
    labels_config = load_yaml(labels_config_path)
    class_mapping = labels_config.get("class_map_examples", {})
    target_label_to_id = {label: index for index, label in enumerate(labels)}

    unified_root = project_root / output_cfg["unified_root"]
    staging_images_dir = unified_root / "staging" / "images"
    staging_labels_dir = unified_root / "staging" / "labels"
    _reset_directory(staging_images_dir)
    _reset_directory(staging_labels_dir)
    for split in ("train", "val", "test"):
        _reset_directory(unified_root / "images" / split)
        _reset_directory(unified_root / "labels" / split)

    included: list[str] = []
    skipped: list[str] = []
    for dataset in datasets:
        processed = _process_dataset(
            spec=dataset,
            target_label_to_id=target_label_to_id,
            class_mapping=class_mapping,
            staging_images_dir=staging_images_dir,
            staging_labels_dir=staging_labels_dir,
            symlink_images=bool(output_cfg.get("symlink_images", True)),
        )
        if processed:
            included.append(dataset.id)
        else:
            skipped.append(dataset.id)

    _split_staging_set(
        staging_images_dir=staging_images_dir,
        staging_labels_dir=staging_labels_dir,
        output_root=unified_root,
        train_ratio=float(output_cfg.get("train_split", 0.7)),
        val_ratio=float(output_cfg.get("val_split", 0.2)),
        test_ratio=float(output_cfg.get("test_split", 0.1)),
        symlink_images=bool(output_cfg.get("symlink_images", True)),
    )
    _write_ultralytics_dataset_yaml(unified_root, labels)
    LOGGER.info("Prepared unified dataset at %s", unified_root)
    return PreparedDatasetSummary(
        unified_root=unified_root,
        labels=labels,
        included_datasets=included,
        skipped_datasets=skipped,
    )
