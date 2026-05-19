"""Hyperparameter and ablation orchestration."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from robotic_vacuum_ai.training.experiments import apply_override, load_training_config
from robotic_vacuum_ai.training.trainer import TrainResult, train_from_config
from robotic_vacuum_ai.utils.config import dump_yaml
from robotic_vacuum_ai.utils.paths import find_project_root


def run_config_variants(base_config_path: str | Path, variants: list[dict[str, Any]]) -> list[TrainResult]:
    base_config = load_training_config(base_config_path)
    project_root = find_project_root()
    generated_config_dir = project_root / "experiments" / "generated_configs"
    generated_config_dir.mkdir(parents=True, exist_ok=True)

    results: list[TrainResult] = []
    for index, variant in enumerate(variants, start=1):
        config = deepcopy(base_config)
        for dotted_key, value in variant.items():
            config = apply_override(config, dotted_key, value)
        config_path = generated_config_dir / f"variant_{index:02d}.yaml"
        dump_yaml(config_path, config)
        results.append(train_from_config(config_path))
    return results


def default_ablation_suite(base_config_path: str | Path) -> list[dict[str, Any]]:
    return [
        {
            "experiment.name": "ablation_yolov8n_fp32",
            "model.weights": "yolov8n.pt",
            "model.half": False,
        },
        {
            "experiment.name": "ablation_yolov8s_fp16",
            "model.weights": "yolov8s.pt",
            "model.half": True,
        },
        {
            "experiment.name": "ablation_yolov8m_fp16",
            "model.weights": "yolov8m.pt",
            "model.half": True,
        },
        {
            "experiment.name": "ablation_low_light_raw",
            "low_light.enabled": True,
            "low_light.synthetic_darkening_prob": 0.0,
        },
        {
            "experiment.name": "ablation_low_light_augmented",
            "low_light.enabled": True,
            "low_light.synthetic_darkening_prob": 0.6,
        },
    ]
