"""Dataset validation checks for YOLO training data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from robotic_vacuum_ai.data.annotation import read_yolo_label_file
from robotic_vacuum_ai.data.duplicates import detect_duplicates


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(slots=True)
class DatasetIssue:
    severity: str
    code: str
    file_path: str
    message: str


def validate_annotation_values(
    label_path: Path,
    class_count: int,
) -> list[DatasetIssue]:
    issues: list[DatasetIssue] = []
    annotations = read_yolo_label_file(label_path)
    for index, annotation in enumerate(annotations):
        if annotation.class_id < 0 or annotation.class_id >= class_count:
            issues.append(
                DatasetIssue(
                    severity="error",
                    code="class_out_of_range",
                    file_path=str(label_path),
                    message=f"Row {index} class id {annotation.class_id} outside 0..{class_count - 1}",
                )
            )
        for attribute_name in ("x_center", "y_center", "width", "height"):
            value = getattr(annotation, attribute_name)
            if not 0.0 <= value <= 1.0:
                issues.append(
                    DatasetIssue(
                        severity="error",
                        code="coordinate_out_of_range",
                        file_path=str(label_path),
                        message=f"Row {index} {attribute_name}={value:.4f} outside 0..1",
                    )
                )
        if annotation.width == 0.0 or annotation.height == 0.0:
            issues.append(
                DatasetIssue(
                    severity="warning",
                    code="degenerate_box",
                    file_path=str(label_path),
                    message=f"Row {index} has zero-area bounding box",
                )
            )
    return issues


def validate_yolo_dataset(
    dataset_root: str | Path,
    class_names: list[str],
    duplicate_threshold: int = 6,
) -> list[DatasetIssue]:
    root = Path(dataset_root)
    issues: list[DatasetIssue] = []
    image_paths: list[Path] = []

    for split in ("train", "val", "test"):
        images_dir = root / "images" / split
        labels_dir = root / "labels" / split
        if not images_dir.exists():
            issues.append(
                DatasetIssue(
                    severity="warning",
                    code="missing_split",
                    file_path=str(images_dir),
                    message=f"Missing image split directory: {split}",
                )
            )
            continue
        for image_path in images_dir.rglob("*"):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            image_paths.append(image_path)
            label_path = labels_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                issues.append(
                    DatasetIssue(
                        severity="warning",
                        code="missing_label",
                        file_path=str(image_path),
                        message="Image is missing a label file; empty label files are preferred.",
                    )
                )
            else:
                issues.extend(validate_annotation_values(label_path, class_count=len(class_names)))

            try:
                with Image.open(image_path) as image:
                    image.verify()
            except Exception as exc:  # pragma: no cover - PIL raises many subclasses
                issues.append(
                    DatasetIssue(
                        severity="error",
                        code="corrupt_image",
                        file_path=str(image_path),
                        message=str(exc),
                    )
                )

    for duplicate in detect_duplicates(image_paths, near_duplicate_threshold=duplicate_threshold):
        severity = "warning" if duplicate.exact_match else "info"
        issues.append(
            DatasetIssue(
                severity=severity,
                code="duplicate_image",
                file_path=str(duplicate.image_b),
                message=(
                    f"Potential duplicate with {duplicate.image_a} "
                    f"(distance={duplicate.distance}, exact={duplicate.exact_match})"
                ),
            )
        )
    return issues
