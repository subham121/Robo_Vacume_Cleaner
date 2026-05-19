"""Experiment tracking adapters for MLflow and Weights & Biases."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from robotic_vacuum_ai.training.experiments import flatten_dict


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class ExperimentTracker:
    backend: str
    experiment_name: str
    tags: dict[str, str] = field(default_factory=dict)
    _run: Any | None = None

    def start(self, config: dict[str, Any]) -> None:
        params = flatten_dict(config)
        if self.backend == "mlflow":
            import mlflow

            mlflow.set_experiment("robotic-vacuum-ai")
            self._run = mlflow.start_run(run_name=self.experiment_name)
            mlflow.set_tags(self.tags)
            mlflow.log_params(params)
            return

        if self.backend == "wandb":
            import wandb

            self._run = wandb.init(
                project="robotic-vacuum-ai",
                name=self.experiment_name,
                config=params,
                tags=sorted(self.tags.values()) if self.tags else None,
            )
            return

        LOGGER.info("Tracking disabled for backend=%s", self.backend)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        if self.backend == "mlflow":
            import mlflow

            mlflow.log_metrics(metrics)
            return

        if self.backend == "wandb" and self._run is not None:
            self._run.log(metrics)

    def log_artifact(self, path: str | Path) -> None:
        if self.backend == "mlflow":
            import mlflow

            mlflow.log_artifact(str(path))
            return

        if self.backend == "wandb" and self._run is not None:
            import wandb

            artifact = wandb.Artifact(name=Path(path).stem, type="experiment_artifact")
            artifact.add_file(str(path))
            self._run.log_artifact(artifact)

    def end(self) -> None:
        if self.backend == "mlflow":
            import mlflow

            mlflow.end_run()
            return

        if self.backend == "wandb" and self._run is not None:
            self._run.finish()
