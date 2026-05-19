PYTHON ?= python3

.PHONY: install install-dev lint test train train-lowlight evaluate benchmark serve export prepare-data

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[dev,dataset]"

lint:
	ruff check src tests
	mypy src

test:
	pytest -q

prepare-data:
	$(PYTHON) -m robotic_vacuum_ai.cli prepare-data --config configs/public_datasets.yaml

train:
	$(PYTHON) -m robotic_vacuum_ai.cli train --config configs/training/base_yolov8n.yaml

train-lowlight:
	$(PYTHON) -m robotic_vacuum_ai.cli train --config configs/training/low_light.yaml

evaluate:
	$(PYTHON) -m robotic_vacuum_ai.cli evaluate --config configs/evaluation/benchmark.yaml

benchmark:
	$(PYTHON) -m robotic_vacuum_ai.cli benchmark --config configs/evaluation/benchmark.yaml

serve:
	uvicorn robotic_vacuum_ai.deployment.api:app --host 0.0.0.0 --port 8000

export:
	$(PYTHON) -m robotic_vacuum_ai.cli export --config configs/inference/runtime.yaml
