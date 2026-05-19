"""Metric extraction helpers."""

from __future__ import annotations

from typing import Any


def harmonic_mean(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def extract_validation_metrics(results: Any) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if hasattr(results, "results_dict"):
        for key, value in results.results_dict.items():
            if isinstance(value, (float, int)):
                metrics[str(key)] = float(value)

    precision = metrics.get("metrics/precision(B)", 0.0)
    recall = metrics.get("metrics/recall(B)", 0.0)
    metrics["metrics/f1(B)"] = harmonic_mean(precision, recall)
    return metrics
