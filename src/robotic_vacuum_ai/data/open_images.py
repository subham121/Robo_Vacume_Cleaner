"""Helpers for exporting focused Open Images subsets via FiftyOne."""

from __future__ import annotations

import logging
from pathlib import Path


LOGGER = logging.getLogger(__name__)


def export_open_images_subset(
    output_dir: str | Path,
    classes: list[str],
    splits: list[str] | None = None,
    max_samples: int | None = None,
) -> None:
    """Download and export a YOLO-ready Open Images subset.

    This is optional because many environments will not have FiftyOne installed.
    """
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "Open Images export requires the optional dataset extras: pip install -e '.[dataset]'"
        ) from exc

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    for split in splits or ["train", "validation"]:
        dataset = foz.load_zoo_dataset(
            "open-images-v7",
            split=split,
            label_types=["detections"],
            classes=classes,
            max_samples=max_samples,
        )
        target_dir = output_root / split
        dataset.export(
            export_dir=str(target_dir),
            dataset_type=fo.types.YOLOv5Dataset,
            label_field="ground_truth",
        )
        LOGGER.info("Exported Open Images split %s to %s", split, target_dir)
