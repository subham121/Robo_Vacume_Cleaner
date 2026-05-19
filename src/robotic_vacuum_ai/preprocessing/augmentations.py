"""Augmentation configuration helpers."""

from __future__ import annotations

from typing import Any


def build_ultralytics_overrides(config: dict[str, Any]) -> dict[str, Any]:
    """Map project config into Ultralytics train overrides."""
    training_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    dataset_cfg = config.get("dataset", {})
    experiment_cfg = config.get("experiment", {})
    return {
        "data": dataset_cfg["data_yaml"],
        "model": model_cfg["weights"],
        "imgsz": model_cfg.get("imgsz", 960),
        "device": model_cfg.get("device", "auto"),
        "workers": model_cfg.get("workers", 4),
        "cache": model_cfg.get("cache", False),
        "project": "experiments",
        "name": experiment_cfg["name"],
        **training_cfg,
    }


def build_custom_aug_notes(config: dict[str, Any]) -> dict[str, float]:
    """Return the non-native augmentations documented for experiments."""
    return config.get("augmentation", {})
