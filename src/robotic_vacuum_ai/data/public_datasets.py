"""Public dataset registry and manifest helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from robotic_vacuum_ai.utils.config import dump_yaml, load_yaml
from robotic_vacuum_ai.utils.paths import find_project_root


@dataclass(slots=True)
class PublicDatasetSpec:
    id: str
    name: str
    task: str
    source_url: str
    license: str
    format: str
    purpose: list[str] = field(default_factory=list)
    target_classes: list[str] = field(default_factory=list)
    local_root: str | None = None
    annotations_path: str | None = None
    images_root: str | None = None
    integration_mode: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PublicDatasetSpec":
        return cls(**payload)

    def resolved_paths(self, project_root: Path | None = None) -> dict[str, Path | None]:
        root = project_root or find_project_root()
        return {
            "local_root": (root / self.local_root).resolve() if self.local_root else None,
            "annotations_path": (
                root / self.annotations_path
            ).resolve()
            if self.annotations_path
            else None,
            "images_root": (root / self.images_root).resolve() if self.images_root else None,
        }


def load_public_dataset_specs(config_path: str | Path) -> tuple[list[PublicDatasetSpec], dict[str, Any]]:
    config = load_yaml(config_path)
    datasets = [PublicDatasetSpec.from_dict(item) for item in config.get("datasets", [])]
    output_cfg = config.get("output", {})
    return datasets, output_cfg


def export_public_dataset_manifest(
    datasets: list[PublicDatasetSpec],
    output_path: str | Path,
) -> None:
    dump_yaml(output_path, {"datasets": [asdict(spec) for spec in datasets]})
