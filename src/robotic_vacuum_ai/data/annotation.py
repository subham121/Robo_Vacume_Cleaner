"""YOLO annotation parsing and serialization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from robotic_vacuum_ai.utils.schemas import BoundingBox


@dataclass(slots=True)
class YoloAnnotation:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    @classmethod
    def from_line(cls, raw_line: str) -> "YoloAnnotation":
        parts = raw_line.strip().split()
        if len(parts) != 5:
            raise ValueError(f"Invalid YOLO annotation line: {raw_line!r}")
        class_id, x_center, y_center, width, height = parts
        return cls(
            class_id=int(class_id),
            x_center=float(x_center),
            y_center=float(y_center),
            width=float(width),
            height=float(height),
        )

    @classmethod
    def from_bbox(
        cls,
        class_id: int,
        bbox: BoundingBox,
        image_width: int,
        image_height: int,
    ) -> "YoloAnnotation":
        x_center = ((bbox.x1 + bbox.x2) / 2.0) / image_width
        y_center = ((bbox.y1 + bbox.y2) / 2.0) / image_height
        width = bbox.width / image_width
        height = bbox.height / image_height
        return cls(class_id, x_center, y_center, width, height)

    def to_line(self) -> str:
        return (
            f"{self.class_id:d} {self.x_center:.6f} {self.y_center:.6f} "
            f"{self.width:.6f} {self.height:.6f}"
        )

    def to_bbox(self, image_width: int, image_height: int) -> BoundingBox:
        width_px = self.width * image_width
        height_px = self.height * image_height
        center_x_px = self.x_center * image_width
        center_y_px = self.y_center * image_height
        return BoundingBox(
            x1=center_x_px - (width_px / 2.0),
            y1=center_y_px - (height_px / 2.0),
            x2=center_x_px + (width_px / 2.0),
            y2=center_y_px + (height_px / 2.0),
        )


def read_yolo_label_file(path: str | Path) -> list[YoloAnnotation]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    annotations: list[YoloAnnotation] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped:
                continue
            annotations.append(YoloAnnotation.from_line(stripped))
    return annotations


def write_yolo_label_file(path: str | Path, annotations: list[YoloAnnotation]) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(annotation.to_line() for annotation in annotations))
        if annotations:
            handle.write("\n")
