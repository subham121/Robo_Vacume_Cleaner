"""Train YOLOv8 models for robotic vacuum floor obstacle detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from robotic_vacuum_ai.preprocessing.augmentations import (
    build_custom_aug_notes,
    build_ultralytics_overrides,
)
from robotic_vacuum_ai.training.experiments import load_training_config, write_experiment_record
from robotic_vacuum_ai.training.low_light_dataset import create_low_light_dataset_variant
from robotic_vacuum_ai.training.tracking import ExperimentTracker
from robotic_vacuum_ai.utils.paths import find_project_root


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class TrainResult:
    experiment_name: str
    save_dir: Path
    best_checkpoint: Path | None
    metrics: dict[str, float]


def _extract_metrics(results: Any) -> dict[str, float]:
    if hasattr(results, "results_dict"):
        return {
            str(key): float(value)
            for key, value in results.results_dict.items()
            if isinstance(value, (float, int))
        }
    if isinstance(results, dict):
        return {str(key): float(value) for key, value in results.items() if isinstance(value, (float, int))}
    return {}


def _prepare_low_light_dataset(config: dict[str, Any]) -> dict[str, Any]:
    low_light_cfg = config.get("low_light", {})
    if not low_light_cfg.get("enabled", False):
        return config

    project_root = find_project_root()
    source_dataset_yaml = config["dataset"]["data_yaml"]
    output_root = project_root / "data" / "interim" / "low_light_variant"
    low_light_dataset_yaml = create_low_light_dataset_variant(
        data_yaml_path=source_dataset_yaml,
        output_root=output_root,
        synthetic_darkening_prob=float(low_light_cfg.get("synthetic_darkening_prob", 0.5)),
        gamma_range=tuple(low_light_cfg.get("gamma_range", [1.6, 3.0])),
        noise_sigma_range=tuple(low_light_cfg.get("noise_sigma_range", [5.0, 25.0])),
    )
    config = {**config}
    config["dataset"] = {**config["dataset"], "data_yaml": str(low_light_dataset_yaml)}
    return config


def train_from_config(config_path: str | Path) -> TrainResult:
    config = load_training_config(config_path)
    config = _prepare_low_light_dataset(config)
    experiment_cfg = config["experiment"]
    experiment_name = experiment_cfg["name"]

    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - optional at test time
        raise ImportError("Ultralytics is required for training.") from exc

    tracker = ExperimentTracker(
        backend=experiment_cfg.get("tracking_backend", "none"),
        experiment_name=experiment_name,
        tags={str(key): str(value) for key, value in experiment_cfg.get("tags", {}).items()},
    )
    tracker.start(config)
    overrides = build_ultralytics_overrides(config)
    LOGGER.info("Training experiment=%s with overrides=%s", experiment_name, overrides)

    model = YOLO(config["model"]["weights"])
    results = model.train(**overrides)
    metrics = _extract_metrics(results)
    metrics["custom_aug_note_count"] = float(len(build_custom_aug_notes(config)))
    tracker.log_metrics(metrics)

    save_dir = Path(getattr(results, "save_dir", find_project_root() / "experiments" / experiment_name))
    save_dir.mkdir(parents=True, exist_ok=True)
    record_path = write_experiment_record(save_dir, config, metrics)
    tracker.log_artifact(record_path)
    best_checkpoint = save_dir / "weights" / "best.pt"
    tracker.end()

    return TrainResult(
        experiment_name=experiment_name,
        save_dir=save_dir,
        best_checkpoint=best_checkpoint if best_checkpoint.exists() else None,
        metrics=metrics,
    )
