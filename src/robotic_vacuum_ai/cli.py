"""CLI entry point for the robotic vacuum AI project."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import uvicorn

from robotic_vacuum_ai.data.prepare_dataset import prepare_unified_dataset
from robotic_vacuum_ai.data.validation import validate_yolo_dataset
from robotic_vacuum_ai.evaluation.benchmark import benchmark_to_dicts, run_benchmark
from robotic_vacuum_ai.evaluation.runner import evaluate_model
from robotic_vacuum_ai.inference.export import export_model
from robotic_vacuum_ai.training.tuning import default_ablation_suite, run_config_variants
from robotic_vacuum_ai.training.trainer import train_from_config
from robotic_vacuum_ai.utils.config import load_yaml
from robotic_vacuum_ai.utils.logging import setup_logging


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Robotic Vacuum AI workflow CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare-data")
    prepare_parser.add_argument("--config", required=True)
    prepare_parser.add_argument("--labels-config", default="configs/labels.yaml")

    validate_parser = subparsers.add_parser("validate-data")
    validate_parser.add_argument("--dataset-root", required=True)
    validate_parser.add_argument("--labels-config", default="configs/labels.yaml")

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config", required=True)

    tune_parser = subparsers.add_parser("tune")
    tune_parser.add_argument("--config", required=True)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--config", required=True)
    evaluate_parser.add_argument("--runtime-config", default="configs/inference/runtime.yaml")

    benchmark_parser = subparsers.add_parser("benchmark")
    benchmark_parser.add_argument("--config", required=True)
    benchmark_parser.add_argument("--runtime-config", default="configs/inference/runtime.yaml")

    export_parser = subparsers.add_parser("export")
    export_parser.add_argument("--config", required=True)
    export_parser.add_argument("--format", default="onnx")

    serve_parser = subparsers.add_parser("serve")
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", default=8000, type=int)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    setup_logging()

    if args.command == "prepare-data":
        summary = prepare_unified_dataset(args.config, labels_config_path=args.labels_config)
        _print_json(
            {
                "unified_root": str(summary.unified_root),
                "labels": summary.labels,
                "included_datasets": summary.included_datasets,
                "skipped_datasets": summary.skipped_datasets,
            }
        )
        return

    if args.command == "validate-data":
        labels = load_yaml(args.labels_config)["labels"]
        issues = validate_yolo_dataset(args.dataset_root, class_names=labels)
        _print_json(
            {
                "issue_count": len(issues),
                "issues": [asdict(issue) for issue in issues],
            }
        )
        return

    if args.command == "train":
        result = train_from_config(args.config)
        _print_json(
            {
                "experiment_name": result.experiment_name,
                "save_dir": str(result.save_dir),
                "best_checkpoint": str(result.best_checkpoint) if result.best_checkpoint else None,
                "metrics": result.metrics,
            }
        )
        return

    if args.command == "tune":
        results = run_config_variants(args.config, default_ablation_suite(args.config))
        _print_json(
            {
                "runs": [
                    {
                        "experiment_name": result.experiment_name,
                        "save_dir": str(result.save_dir),
                        "best_checkpoint": (
                            str(result.best_checkpoint) if result.best_checkpoint else None
                        ),
                        "metrics": result.metrics,
                    }
                    for result in results
                ]
            }
        )
        return

    if args.command == "evaluate":
        _print_json(evaluate_model(args.config, runtime_config_path=args.runtime_config))
        return

    if args.command == "benchmark":
        samples = run_benchmark(args.config, runtime_config_path=args.runtime_config)
        _print_json({"benchmarks": benchmark_to_dicts(samples)})
        return

    if args.command == "export":
        export_path = export_model(args.config, export_format=args.format)
        _print_json({"exported_model": str(export_path)})
        return

    if args.command == "serve":
        uvicorn.run("robotic_vacuum_ai.deployment.api:app", host=args.host, port=args.port)
        return

    parser.error(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
