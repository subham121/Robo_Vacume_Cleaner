"""Project path helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical project directories used across the codebase."""

    root: Path
    configs: Path
    data: Path
    docs: Path
    experiments: Path
    models: Path
    reports: Path


def find_project_root(start: Path | None = None) -> Path:
    """Find the repository root by looking for ``pyproject.toml``."""
    cursor = (start or Path.cwd()).resolve()
    for candidate in [cursor, *cursor.parents]:
        if (candidate / "pyproject.toml").exists():
            return candidate
    raise FileNotFoundError("Unable to locate project root containing pyproject.toml")


def get_project_paths(start: Path | None = None) -> ProjectPaths:
    """Return normalized project directories."""
    root = find_project_root(start)
    return ProjectPaths(
        root=root,
        configs=root / "configs",
        data=root / "data",
        docs=root / "docs",
        experiments=root / "experiments",
        models=root / "models",
        reports=root / "reports",
    )
