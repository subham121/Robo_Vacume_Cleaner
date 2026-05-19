# Architecture

## System Overview

The repository is designed like a production perception subsystem with explicit separation between:

- dataset engineering
- training orchestration
- online inference
- geometry estimation
- navigation handoff
- deployment and evaluation

## End-to-End Runtime

```mermaid
flowchart TD
    A["Robot RGB camera"] --> B["Frame preprocessing"]
    B --> C{"Low-light?"}
    C -- "Yes" --> D["Enhancement\nGamma / CLAHE / Denoise"]
    C -- "No" --> E["Raw frame"]
    D --> F["YOLOv8 inference"]
    E --> F
    F --> G["Postprocess detections"]
    G --> H["Distance estimator"]
    G --> I["Coordinate estimator"]
    H --> J["Perception payload builder"]
    I --> J
    J --> K["Navigation command generator"]
    J --> L["API response / WebSocket event"]
```

## Training Pipeline

```mermaid
flowchart LR
    A["Public datasets + custom robot captures"] --> B["Format conversion"]
    B --> C["Unified YOLO dataset"]
    C --> D["Validation and duplicate checks"]
    D --> E["Phase 1 training\nstandard lighting"]
    E --> F["Phase 2 fine-tuning\nlow-light variant"]
    F --> G["Validation and benchmarking"]
    G --> H["Export and deployment artifacts"]
```

## Inference Pipeline

```mermaid
sequenceDiagram
    participant Cam as Camera
    participant Pre as Preprocessing
    participant Det as YOLOv8
    participant Geo as Geometry
    participant Nav as Navigation
    participant API as API Client

    Cam->>Pre: RGB frame
    Pre->>Det: enhanced or raw frame
    Det->>Geo: boxes + scores + labels
    Geo->>Nav: distance + robot-relative x/y
    Nav->>API: action recommendation
    Geo->>API: structured object payload
```

## Navigation Communication

```mermaid
flowchart LR
    A["Detections"] --> B["Risk scoring"]
    B --> C{"Distance and class priority"}
    C -->|Critical| D["stop"]
    C -->|Near and centered| E["avoid_obstacle"]
    C -->|Near and left| F["turn_right"]
    C -->|Near and right| G["turn_left"]
    C -->|No risk| H["proceed"]
```

## Deployment Architecture

```mermaid
flowchart TD
    A["Client\nwebcam / RTSP / simulator"] --> B["FastAPI"]
    B --> C["Perception pipeline"]
    C --> D["Ultralytics PT / ONNX / TensorRT artifact"]
    C --> E["Navigation payload"]
    D --> F["CPU edge node"]
    D --> G["GPU workstation"]
```

## Module Boundaries

- `data/`: public dataset manifests, conversion, validation, duplicate checks
- `preprocessing/`: low-light enhancement and camera calibration helpers
- `training/`: transfer learning, phase-based training, experiment tracking, ablations
- `inference/`: runtime prediction, frame annotation, video iteration, model export
- `geometry/`: approximate distance and robot-relative coordinates
- `navigation_interface/`: decision policy and payload shaping
- `evaluation/`: metrics, runtime benchmarks, failure-analysis inputs
- `deployment/`: FastAPI application and real-time endpoints

## Transfer Learning Strategy

### Backbone choice

Start with pretrained YOLOv8 weights:

- `yolov8n.pt` for aggressive edge constraints
- `yolov8s.pt` for a balanced speed/accuracy point
- `yolov8m.pt` for higher accuracy studies

### Fine-tuning stages

1. Phase 1 adapts the detector to floor-object classes under normal indoor lighting.
2. Phase 2 reuses the phase-1 checkpoint and fine-tunes on synthetic and real low-light data.
3. Ablations compare model scale, low-light augmentation, and enhancement choices.

## Geometry Assumptions

Distance estimation is approximate and intended for local navigation heuristics, not precise mapping.

Assumptions:

- objects of the same class have a rough canonical size prior
- the camera is rigidly mounted at a known height and pitch
- the bottom edge of the bounding box approximately touches the floor contact point
- robot motion is slow enough that moderate monocular geometry is still useful

Distance is blended from:

- size-based pinhole projection
- ground-plane ray intersection using camera pitch and mounting height

Relative position is estimated as:

- `x`: lateral offset in meters
- `y`: forward distance in meters

## Why This Structure Feels Production-Like

- config-driven entry points rather than notebook-only logic
- explicit data-quality gates before training
- typed shared schemas for prediction contracts
- reusable CLI for local ops and CI
- deployable API and Docker assets
- experiment tracking and benchmark outputs built into the codebase
