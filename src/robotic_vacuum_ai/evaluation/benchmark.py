"""Inference benchmarking utilities."""

from __future__ import annotations

import itertools
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psutil

from robotic_vacuum_ai.inference.pipeline import YoloV8PerceptionPipeline
from robotic_vacuum_ai.utils.config import load_yaml
from robotic_vacuum_ai.utils.schemas import BenchmarkSample


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _iter_benchmark_images(image_dir: Path) -> list[Path]:
    return [path for path in sorted(image_dir.glob("*")) if path.suffix.lower() in IMAGE_SUFFIXES]


def run_benchmark(
    evaluation_config_path: str | Path,
    runtime_config_path: str | Path = "configs/inference/runtime.yaml",
) -> list[BenchmarkSample]:
    benchmark_cfg = load_yaml(evaluation_config_path)["benchmark"]
    runtime_config = load_yaml(runtime_config_path)
    image_dir = Path(benchmark_cfg["image_dir"])
    images = _iter_benchmark_images(image_dir)
    if not images:
        raise FileNotFoundError(f"No benchmark images found in {image_dir}")

    process = psutil.Process()
    samples: list[BenchmarkSample] = []
    iterations = int(benchmark_cfg.get("iterations", len(images)))
    warmup = int(benchmark_cfg.get("warmup", 10))

    combos = itertools.product(
        benchmark_cfg.get("backends", ["ultralytics"]),
        benchmark_cfg.get("devices", ["cpu"]),
        benchmark_cfg.get("precisions", ["fp32"]),
    )
    for backend, device, precision in combos:
        config = {
            **runtime_config,
            "model": {
                **runtime_config["model"],
                "backend": backend,
                "device": device,
                "half": precision == "fp16",
            },
        }
        pipeline = YoloV8PerceptionPipeline(config)

        warmup_images = [images[index % len(images)] for index in range(warmup)]
        for image_path in warmup_images:
            pipeline.predict_image(image_path)

        durations_ms: list[float] = []
        cpu_samples: list[float] = []
        memory_samples: list[float] = []
        loop_images = [images[index % len(images)] for index in range(iterations)]
        for image_path in loop_images:
            start = time.perf_counter()
            pipeline.predict_image(image_path)
            durations_ms.append((time.perf_counter() - start) * 1000.0)
            cpu_samples.append(process.cpu_percent(interval=None))
            memory_samples.append(process.memory_info().rss / (1024 * 1024))

        mean_latency_ms = sum(durations_ms) / len(durations_ms)
        fps = 1000.0 / mean_latency_ms if mean_latency_ms > 0 else 0.0
        samples.append(
            BenchmarkSample(
                backend=backend,
                precision=precision,
                latency_ms=round(mean_latency_ms, 2),
                fps=round(fps, 2),
                cpu_percent=round(sum(cpu_samples) / max(len(cpu_samples), 1), 2),
                memory_mb=round(sum(memory_samples) / max(len(memory_samples), 1), 2),
                gpu_memory_mb=None,
            )
        )
    return samples


def benchmark_to_dicts(samples: list[BenchmarkSample]) -> list[dict[str, Any]]:
    return [asdict(sample) for sample in samples]
