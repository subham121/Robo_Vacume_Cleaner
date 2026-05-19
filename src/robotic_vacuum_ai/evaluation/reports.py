"""Reporting helpers for metrics and benchmark outputs."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
import seaborn as sns

from robotic_vacuum_ai.utils.schemas import BenchmarkSample


matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write_json_report(path: str | Path, payload: dict[str, Any]) -> Path:
    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return report_path


def write_benchmark_reports(samples: list[BenchmarkSample], output_dir: str | Path) -> list[Path]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame([asdict(sample) for sample in samples])
    csv_path = output_root / "benchmark_results.csv"
    dataframe.to_csv(csv_path, index=False)

    figure_path = output_root / "benchmark_latency_fps.png"
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=dataframe, x="latency_ms", y="fps", hue="backend", style="precision", s=120)
    plt.title("Latency vs FPS")
    plt.tight_layout()
    plt.savefig(figure_path, dpi=200)
    plt.close()

    return [csv_path, figure_path]
