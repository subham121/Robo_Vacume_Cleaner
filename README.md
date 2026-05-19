# Robotic Vacuum AI

Production-style computer vision system for robotic floor obstacle detection using Ultralytics YOLOv8, transfer learning, low-light robustness, monocular distance estimation, robot-relative coordinate estimation, benchmarking, and FastAPI deployment.

## Problem Statement

Robotic vacuum cleaners struggle with small, deformable, low-contrast, and partially occluded household obstacles captured from a very low camera viewpoint. This repository is structured as a realistic perception stack for a floor-cleaning robot that must:

- detect floor obstacles in real time
- estimate approximate object distance from the robot
- estimate object coordinates in the robot frame
- publish structured outputs to a navigation controller
- remain functional in dim indoor and night conditions
- support deployable edge inference workflows

Example navigation payload:

```json
{
  "objects": [
    {
      "label": "toy",
      "confidence": 0.91,
      "bbox": [151.4, 302.9, 264.1, 451.8],
      "distance_cm": 45.2,
      "relative_position": {
        "x": -0.2,
        "y": 0.4
      },
      "risk_level": "high"
    }
  ],
  "command": {
    "action": "avoid_obstacle",
    "reason": "toy detected at 45.2 cm with risk=high.",
    "blocking": false,
    "targets": ["toy"]
  }
}
```

## Why YOLOv8

YOLOv8 was selected because it offers:

- a mature Ultralytics training and export toolchain
- strong small-model performance for edge deployment
- convenient transfer learning from pretrained weights
- direct export paths to ONNX and TensorRT-compatible artifacts
- built-in validation, benchmarking, and visualization support

Reference docs:

- [Ultralytics YOLO Python usage](https://docs.ultralytics.com/usage/python/)
- [Ultralytics model export](https://docs.ultralytics.com/modes/export/)
- [Ultralytics Open Images integration notes](https://docs.ultralytics.com/datasets/detect/open-images-v7/)

## Architecture

```mermaid
flowchart LR
    A["Low-angle RGB camera"] --> B["Preprocessing\nlow-light detection\ngamma/CLAHE/denoise"]
    B --> C["YOLOv8 detector"]
    C --> D["Distance estimator\nsize prior + ground-plane heuristic"]
    C --> E["Coordinate estimator\nrobot-relative x/y"]
    D --> F["Structured perception payload"]
    E --> F
    F --> G["Mock navigation controller"]
    G --> H["Stop / Slow / Turn / Avoid"]
    F --> I["FastAPI / WebSocket / Video inference API"]
```

More diagrams live in [docs/architecture.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/architecture.md).

## Public Dataset Strategy

The repository includes a configurable dataset manifest in [configs/public_datasets.yaml](/Users/subhasishmishra/Robo_Vacume_Cleaner/configs/public_datasets.yaml) and a unification pipeline in [src/robotic_vacuum_ai/data/prepare_dataset.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/data/prepare_dataset.py).

Primary public sources:

- [Open Images V7](https://docs.ultralytics.com/datasets/detect/open-images-v7/) for broad household object coverage
- [COCO 2017 detection](https://cocodataset.org/dataset/detection-2017.htm) for general objectness, pets, and indoor negatives
- [TACO](https://github.com/pedropro/TACO) for small clutter and plastic-like obstacles
- [ExDark](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) for low-light object detection robustness
- [OCID](https://www.acin.tuwien.ac.at/en/vision-for-robotics/software-tools/object-clutter-indoor-dataset/) for cluttered indoor robotics context
- [OpenLORIS-Object](https://lifelong-robotic-vision.github.io/dataset/Data_Object-Recognition.html) for robot-mounted domain shift, scale, clutter, and illumination changes

Detailed rationale and mapping strategy: [docs/dataset_strategy.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/dataset_strategy.md)

## Training Plan

### Phase 1: Base indoor floor-object detection

- transfer learning from `yolov8n.pt`, `yolov8s.pt`, or `yolov8m.pt`
- YOLO-native geometric and photometric augmentation
- curated floor-obstacle label taxonomy
- experiment tracking with MLflow or Weights & Biases

Config entry point:

- [configs/training/base_yolov8n.yaml](/Users/subhasishmishra/Robo_Vacume_Cleaner/configs/training/base_yolov8n.yaml)

### Phase 2: Low-light and night robustness

- synthetic darkening via gamma, contrast reduction, and noise injection
- optional preprocessing enhancement before inference
- comparative evaluation of raw, enhanced, retrained, and combined settings

Config entry point:

- [configs/training/low_light.yaml](/Users/subhasishmishra/Robo_Vacume_Cleaner/configs/training/low_light.yaml)

Supporting modules:

- [src/robotic_vacuum_ai/preprocessing/low_light.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/preprocessing/low_light.py)
- [src/robotic_vacuum_ai/training/low_light_dataset.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/training/low_light_dataset.py)

## Distance and Coordinate Estimation

This project implements approximate monocular geometry suitable for navigation hints rather than metric-grade SLAM.

Distance estimate:

- object-size prior from [configs/labels.yaml](/Users/subhasishmishra/Robo_Vacume_Cleaner/configs/labels.yaml)
- pinhole projection using focal length in pixels
- optional ground-plane correction from camera pitch and mounting height

Relative coordinates:

- horizontal angle from bounding-box bottom-center pixel
- lateral `x` from `distance * tan(theta)`
- forward `y` from the remaining planar distance

Core modules:

- [src/robotic_vacuum_ai/geometry/distance.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/geometry/distance.py)
- [src/robotic_vacuum_ai/geometry/coordinates.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/geometry/coordinates.py)

Assumptions are documented in [docs/architecture.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/architecture.md).

## Deployment Features

- image inference endpoint
- video file inference endpoint
- RTSP or webcam-style source inference endpoint
- WebSocket endpoint for real-time frame predictions
- CPU Docker image and GPU Docker image
- ONNX export helper for edge deployment

API entry point:

- [src/robotic_vacuum_ai/deployment/api.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/deployment/api.py)

Deployment guide:

- [docs/deployment.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/deployment.md)
- [docs/api.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/api.md)

## Repository Layout

```text
robotic-vacuum-ai/
├── configs/
├── data/
├── docker/
├── docs/
├── experiments/
├── models/
├── notebooks/
├── src/robotic_vacuum_ai/
│   ├── data/
│   ├── deployment/
│   ├── evaluation/
│   ├── geometry/
│   ├── inference/
│   ├── navigation_interface/
│   ├── preprocessing/
│   ├── training/
│   └── utils/
├── tests/
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── pyproject.toml
```

## Quickstart

### 1. Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,dataset]"
```

### 2. Prepare unified YOLO dataset

```bash
rvac prepare-data --config configs/public_datasets.yaml
rvac validate-data --dataset-root data/processed/floor_obstacles_yolo
```

### 3. Train

```bash
rvac train --config configs/training/base_yolov8n.yaml
rvac train --config configs/training/low_light.yaml
```

### 4. Run ablations

```bash
rvac tune --config configs/training/base_yolov8n.yaml
```

### 5. Evaluate and benchmark

```bash
rvac evaluate --config configs/evaluation/benchmark.yaml
rvac benchmark --config configs/evaluation/benchmark.yaml
```

### 6. Export for edge deployment

```bash
rvac export --config configs/inference/runtime.yaml --format onnx
```

### 7. Start the API

```bash
rvac serve --host 0.0.0.0 --port 8000
```

## Docker

CPU:

```bash
docker compose --profile cpu up --build
```

GPU:

```bash
docker compose --profile gpu up --build
```

## Evaluation and Benchmarking

The evaluation stack combines:

- Ultralytics validation metrics such as precision, recall, mAP50, and mAP50-95
- derived F1 score
- latency and FPS benchmarking across device and precision settings
- CPU and memory usage monitoring
- structured failure analysis hooks for low-light, blur, and occlusion metadata

Relevant modules:

- [src/robotic_vacuum_ai/evaluation/runner.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/evaluation/runner.py)
- [src/robotic_vacuum_ai/evaluation/benchmark.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/evaluation/benchmark.py)
- [src/robotic_vacuum_ai/evaluation/error_analysis.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/evaluation/error_analysis.py)

Detailed benchmarking protocol: [docs/benchmarking.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/benchmarking.md)

## Navigation Integration

The mock controller uses obstacle class, distance, and lateral position to produce:

- `stop`
- `avoid_obstacle`
- `turn_left`
- `turn_right`
- `proceed`

Implementation:

- [src/robotic_vacuum_ai/navigation_interface/controller.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/navigation_interface/controller.py)

## Documentation Map

- [docs/architecture.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/architecture.md)
- [docs/source_code_reference.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/source_code_reference.md)
- [docs/system_design_detailed.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/system_design_detailed.md)
- [docs/scalability_monitoring.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/scalability_monitoring.md)
- [docs/interview_qa.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/interview_qa.md)
- [docs/dataset_strategy.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/dataset_strategy.md)
- [docs/annotation_guidelines.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/annotation_guidelines.md)
- [docs/low_light_study.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/low_light_study.md)
- [docs/benchmarking.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/benchmarking.md)
- [docs/api.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/api.md)
- [docs/deployment.md](/Users/subhasishmishra/Robo_Vacume_Cleaner/docs/deployment.md)
