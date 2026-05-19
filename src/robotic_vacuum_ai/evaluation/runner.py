"""Evaluation runner combining Ultralytics validation and runtime benchmarks."""

from __future__ import annotations

from pathlib import Path

from robotic_vacuum_ai.evaluation.benchmark import benchmark_to_dicts, run_benchmark
from robotic_vacuum_ai.evaluation.metrics import extract_validation_metrics
from robotic_vacuum_ai.evaluation.reports import write_benchmark_reports, write_json_report
from robotic_vacuum_ai.utils.config import load_yaml


def evaluate_model(
    evaluation_config_path: str | Path,
    runtime_config_path: str | Path = "configs/inference/runtime.yaml",
) -> dict[str, object]:
    evaluation_config = load_yaml(evaluation_config_path)
    runtime_config = load_yaml(runtime_config_path)
    model_weights = runtime_config["model"]["weights"]

    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - optional at test time
        raise ImportError("Ultralytics is required for evaluation.") from exc

    model = YOLO(model_weights)
    val_cfg = evaluation_config["evaluation"]
    val_results = model.val(
        data=val_cfg["data_yaml"],
        split=val_cfg.get("split", "test"),
        conf=val_cfg.get("conf_threshold", 0.25),
        iou=val_cfg.get("iou_threshold", 0.5),
        plots=True,
        save_json=True,
    )
    validation_metrics = extract_validation_metrics(val_results)

    benchmarks = run_benchmark(evaluation_config_path, runtime_config_path=runtime_config_path)
    output_dir = Path(val_cfg.get("save_dir", "reports/evaluation"))
    benchmark_artifacts = write_benchmark_reports(benchmarks, output_dir / "benchmark")
    summary_payload = {
        "validation_metrics": validation_metrics,
        "benchmarks": benchmark_to_dicts(benchmarks),
        "benchmark_artifacts": [str(path) for path in benchmark_artifacts],
        "val_save_dir": str(getattr(val_results, "save_dir", output_dir)),
    }
    write_json_report(output_dir / "evaluation_summary.json", summary_payload)
    return summary_payload
