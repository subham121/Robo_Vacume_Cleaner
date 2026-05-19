"""Experiment configuration utilities."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from robotic_vacuum_ai.utils.config import deep_merge, load_yaml
from robotic_vacuum_ai.utils.paths import find_project_root


def load_training_config(config_path: str | Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    parent_path = config.get("inherits")
    if parent_path:
        parent_config = load_training_config(parent_path)
        return deep_merge(parent_config, {key: value for key, value in config.items() if key != "inherits"})
    return config


def flatten_dict(payload: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in payload.items():
        compound_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(flatten_dict(value, compound_key))
        else:
            flattened[compound_key] = value
    return flattened


def apply_override(config: dict[str, Any], dotted_key: str, value: Any) -> dict[str, Any]:
    updated = deepcopy(config)
    cursor: dict[str, Any] = updated
    keys = dotted_key.split(".")
    for key in keys[:-1]:
        cursor = cursor.setdefault(key, {})
    cursor[keys[-1]] = value
    return updated


def write_experiment_record(save_dir: str | Path, config: dict[str, Any], metrics: dict[str, Any]) -> Path:
    output_dir = Path(save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    record_path = output_dir / "experiment_record.json"
    with record_path.open("w", encoding="utf-8") as handle:
        json.dump({"config": config, "metrics": metrics}, handle, indent=2)
    return record_path


def experiment_output_root() -> Path:
    return find_project_root() / "experiments"
