"""Create a synthetic low-light variant of a YOLO dataset."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import cv2

from robotic_vacuum_ai.preprocessing.low_light import simulate_low_light
from robotic_vacuum_ai.utils.config import dump_yaml, load_yaml


def _copy_labels(source_dir: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for label_file in source_dir.glob("*.txt"):
        shutil.copy2(label_file, target_dir / label_file.name)


def create_low_light_dataset_variant(
    data_yaml_path: str | Path,
    output_root: str | Path,
    synthetic_darkening_prob: float = 0.5,
    gamma_range: tuple[float, float] = (1.6, 3.0),
    noise_sigma_range: tuple[float, float] = (5.0, 25.0),
    seed: int = 7,
) -> Path:
    payload = load_yaml(data_yaml_path)
    dataset_root = Path(payload["path"])
    output_dir = Path(output_root)
    randomizer = random.Random(seed)

    for split in ("train", "val", "test"):
        image_source = dataset_root / "images" / split
        label_source = dataset_root / "labels" / split
        image_target = output_dir / "images" / split
        label_target = output_dir / "labels" / split
        image_target.mkdir(parents=True, exist_ok=True)
        _copy_labels(label_source, label_target)

        for image_path in image_source.glob("*"):
            frame = cv2.imread(str(image_path))
            if frame is None:
                continue
            should_darken = split != "train" or randomizer.random() < synthetic_darkening_prob
            if should_darken:
                gamma = randomizer.uniform(*gamma_range)
                noise = randomizer.uniform(*noise_sigma_range)
                frame = simulate_low_light(frame, gamma=gamma, noise_sigma=noise)
            cv2.imwrite(str(image_target / image_path.name), frame)

    dataset_yaml_output = output_dir / "dataset.yaml"
    dump_yaml(
        dataset_yaml_output,
        {
            **payload,
            "path": str(output_dir.resolve()),
        },
    )
    return dataset_yaml_output
