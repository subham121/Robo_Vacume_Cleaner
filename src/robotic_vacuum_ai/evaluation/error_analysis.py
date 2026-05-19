"""Structured error analysis helpers."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(slots=True)
class FailureSummary:
    totals: dict[str, int]
    by_lighting: dict[str, int]
    by_occlusion: dict[str, int]
    by_motion_blur: dict[str, int]


def summarize_failures(metadata_csv: str | Path) -> FailureSummary:
    frame_df = pd.read_csv(metadata_csv)
    if "outcome" not in frame_df.columns:
        raise ValueError("metadata CSV must contain an 'outcome' column")

    failures = frame_df[frame_df["outcome"] != "tp"]
    return FailureSummary(
        totals=dict(Counter(failures["outcome"])),
        by_lighting=dict(Counter(failures.get("lighting_condition", pd.Series(dtype="object")))),
        by_occlusion=dict(Counter(failures.get("occlusion_level", pd.Series(dtype="object")))),
        by_motion_blur=dict(Counter(failures.get("motion_blur", pd.Series(dtype="object")))),
    )


def failure_summary_to_markdown(summary: FailureSummary) -> str:
    sections = [
        "# Failure Analysis",
        "## Totals",
        *(f"- {key}: {value}" for key, value in summary.totals.items()),
        "## Lighting",
        *(f"- {key}: {value}" for key, value in summary.by_lighting.items()),
        "## Occlusion",
        *(f"- {key}: {value}" for key, value in summary.by_occlusion.items()),
        "## Motion Blur",
        *(f"- {key}: {value}" for key, value in summary.by_motion_blur.items()),
    ]
    return "\n".join(sections) + "\n"
