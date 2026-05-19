"""Model export helpers for ONNX and TensorRT workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from robotic_vacuum_ai.utils.config import load_yaml


def export_model(runtime_config_path: str | Path, export_format: str = "onnx") -> Path:
    config = load_yaml(runtime_config_path)
    model_cfg: dict[str, Any] = config["model"]
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - optional at test time
        raise ImportError("Ultralytics is required for export operations.") from exc

    model = YOLO(model_cfg["weights"])
    export_kwargs = {
        "format": export_format,
        "imgsz": model_cfg.get("imgsz", 960),
        "half": model_cfg.get("half", False),
        "dynamic": True,
    }
    exported_path = Path(model.export(**export_kwargs))
    return exported_path
