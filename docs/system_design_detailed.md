# Detailed System Design

## Objective

Design a production-grade perception subsystem for a robotic vacuum cleaner that detects low-floor obstacles in real time, estimates relative position and approximate distance, and communicates action-oriented outputs to a navigation layer.

This document goes beyond the current local code structure and describes the full system design needed for a robust deployment.

## Functional Scope

The system must:

- accept frames from a low-angle RGB camera
- detect floor hazards and clutter with YOLOv8
- estimate approximate distance and relative position
- emit structured payloads for navigation
- support normal and low-light operation
- work in single-frame, video, and streaming modes
- support edge-device deployment and cloud-assisted operations

## Non-Functional Requirements

- low latency for near-real-time navigation decisions
- predictable throughput under continuous frame streams
- deployment portability across CPU, GPU, and Jetson-like edge targets
- observability across data, model, inference, and API layers
- safe degradation when performance drops or model confidence is weak
- modularity so data, model, serving, and monitoring can evolve independently

## Current Implementation Boundary

Implemented directly in this repository:

- single-process training workflows
- single-service inference API
- low-light preprocessing
- heuristic geometry estimation
- mock navigation decision layer
- offline evaluation and benchmarking

Production design described in this document additionally recommends:

- model registry
- artifact store
- message broker or stream ingestion layer
- observability stack
- autoscaling policies
- canary releases and rollback paths

## System Context

```mermaid
flowchart LR
    A["Robot camera"] --> B["Perception service"]
    B --> C["Navigation controller"]
    B --> D["Telemetry pipeline"]
    E["Dataset sources"] --> F["Data engineering pipeline"]
    F --> G["Training pipeline"]
    G --> H["Model registry / artifact store"]
    H --> B
    D --> I["Monitoring and alerting"]
```

## Level 1 Architecture

```mermaid
flowchart TD
    subgraph Edge["Robot / Edge Device"]
        CAM["Low-angle RGB camera"]
        PRE["Low-light preprocessing"]
        INF["YOLOv8 inference runtime"]
        GEO["Distance + coordinate estimator"]
        NAV["Local navigation policy adapter"]
    end

    subgraph Platform["Training and Operations Platform"]
        ING["Dataset ingestion"]
        QA["Annotation QA and duplicate checks"]
        TRAIN["Training and fine-tuning"]
        EVAL["Validation and benchmarking"]
        REG["Model registry / artifact storage"]
        OBS["Metrics, logs, traces"]
    end

    CAM --> PRE
    PRE --> INF
    INF --> GEO
    GEO --> NAV
    NAV --> OBS
    INF --> OBS
    ING --> QA
    QA --> TRAIN
    TRAIN --> EVAL
    EVAL --> REG
    REG --> INF
```

## Level 2 Runtime Pipeline

```mermaid
flowchart LR
    A["Incoming frame"] --> B{"Brightness below threshold?"}
    B -- "Yes" --> C["Enhance with gamma/CLAHE/denoise"]
    B -- "No" --> D["Use raw frame"]
    C --> E["Resize / normalize inside YOLO runtime"]
    D --> E
    E --> F["YOLOv8 forward pass"]
    F --> G["Boxes / classes / scores"]
    G --> H["Approximate distance estimator"]
    G --> I["Relative coordinate estimator"]
    H --> J["Detection objects"]
    I --> J
    J --> K["Risk scoring"]
    K --> L["Navigation action"]
    J --> M["Structured JSON payload"]
    L --> M
```

## Sequence Diagram for Real-Time Inference

```mermaid
sequenceDiagram
    participant Camera
    participant API as "API / Stream Adapter"
    participant Pre as "Low-light Preprocessing"
    participant Model as "YOLOv8 Runtime"
    participant Geo as "Geometry Estimator"
    participant Nav as "Navigation Adapter"
    participant Client as "Simulator / Robot Controller"

    Camera->>API: frame
    API->>Pre: decode + inspect brightness
    Pre-->>API: raw or enhanced frame
    API->>Model: predict(frame)
    Model-->>API: boxes + labels + scores
    API->>Geo: estimate distance and x/y
    Geo-->>API: enriched detections
    API->>Nav: assign risk and action
    Nav-->>API: command
    API-->>Client: structured prediction payload
```

## Training System Design

```mermaid
flowchart TD
    A["Public datasets"] --> B["Dataset registry"]
    C["Custom robot captures"] --> B
    B --> D["Format conversion"]
    D --> E["Class remapping"]
    E --> F["Validation and QA"]
    F --> G["Unified YOLO dataset"]
    G --> H["Phase 1 base training"]
    G --> I["Low-light variant generator"]
    I --> J["Phase 2 low-light fine-tuning"]
    H --> K["Ablation and model-scale comparison"]
    J --> K
    K --> L["Validation / benchmark reports"]
    L --> M["Model registry / exports"]
```

## Component Breakdown

### 1. Camera Input Layer

Responsibilities:

- acquire frames from USB camera, onboard camera, webcam index, RTSP, or recorded video
- preserve timestamp and source identity
- ensure frame decoding succeeds before inference starts

Operational concerns:

- frame drops
- malformed stream packets
- variable FPS across environments
- motion blur during turns

### 2. Preprocessing Layer

Responsibilities:

- decide whether low-light enhancement is necessary
- apply enhancement only when beneficial

Why gate enhancement:

- always-on enhancement increases latency
- daytime frames often do not benefit and can even be degraded

Production recommendation:

- expose the brightness threshold as a remotely configurable runtime parameter
- log the enhancement activation rate to measure how often the night pipeline is used

### 3. Detection Layer

Responsibilities:

- load the selected YOLOv8 model
- run forward inference
- produce raw detections with classes and confidences

Model variants:

- `yolov8n`: edge-first
- `yolov8s`: balanced default
- `yolov8m`: accuracy-oriented

Production recommendation:

- treat the model artifact as a versioned deployable object with metadata:
  - training dataset version
  - label taxonomy version
  - calibration assumptions
  - benchmark profile

### 4. Geometry Layer

Responsibilities:

- estimate approximate distance
- estimate relative `x` and `y` position

Design choice:

- use a blended heuristic rather than pretending monocular RGB gives precise depth

Production recommendation:

- attach confidence bands to distance estimates
- optionally route safety-critical low-confidence detections to a conservative navigation policy

### 5. Navigation Adapter

Responsibilities:

- map detections into operational actions like `stop`, `avoid_obstacle`, `turn_left`, `turn_right`, `proceed`

Why keep this separate from perception:

- perception produces evidence
- navigation consumes that evidence
- separating them makes the handoff inspectable, testable, and replaceable

### 6. API and Integration Layer

Responsibilities:

- expose frame inference over HTTP and WebSocket
- handle uploaded images and videos
- support simulators and test harnesses

Production recommendation:

- separate file-processing APIs from low-latency live-stream APIs
- use dedicated worker pools because live inference and long video jobs have different latency expectations

## Data Contracts

### Detection payload

```json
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
```

### Frame-level payload

```json
{
  "source_id": "frame_000023",
  "image_width": 1280,
  "image_height": 720,
  "model_name": "best.pt",
  "latency_ms": 23.4,
  "timestamp_utc": "2026-05-19T12:30:41+00:00",
  "objects": [],
  "command": {
    "action": "proceed",
    "reason": "No floor obstacles detected in the current frame.",
    "blocking": false,
    "targets": []
  }
}
```

## Deployment Topologies

### Topology A: Single edge process

Best for:

- robot-local inference
- low network dependency
- direct camera-to-actuation loop

Strengths:

- lowest end-to-end latency
- privacy-preserving
- works offline

Weaknesses:

- limited compute
- harder centralized visibility

### Topology B: Edge inference plus cloud telemetry

Best for:

- fleets of robots
- centralized monitoring
- performance analytics and incident response

Design:

- inference stays local on robot
- telemetry and selected frames are uploaded asynchronously
- retraining uses cloud-side data lake and experiment platform

### Topology C: Hybrid offboard inference

Best for:

- lab simulation
- high-power prototyping
- multi-camera experimentation

Weaknesses:

- network jitter can hurt real-time control
- less appropriate for production home robotics unless used as a fallback or debug mode

## Scalability Architecture

```mermaid
flowchart TD
    subgraph Robots["Robot Fleet"]
        R1["Robot 1 edge runtime"]
        R2["Robot 2 edge runtime"]
        RN["Robot N edge runtime"]
    end

    subgraph Cloud["Cloud Platform"]
        GW["API gateway"]
        MQ["Telemetry queue / stream bus"]
        OBJ["Object storage"]
        TS["Time-series metrics store"]
        LOG["Central log store"]
        TR["Trace backend"]
        FEAT["Feature and dataset store"]
        TRAIN["Scheduled training jobs"]
        REG["Model registry"]
        DASH["Dashboards and alerting"]
    end

    R1 --> MQ
    R2 --> MQ
    RN --> MQ
    MQ --> OBJ
    MQ --> TS
    MQ --> LOG
    MQ --> TR
    OBJ --> FEAT
    FEAT --> TRAIN
    TRAIN --> REG
    REG --> GW
    TS --> DASH
    LOG --> DASH
    TR --> DASH
```

## Failure Handling Design

### Runtime failure classes

- camera read failure
- frame decode failure
- model load failure
- inference timeout
- telemetry publish failure
- resource exhaustion

### Recommended behavior

- if a frame fails to decode, discard it and increment an error counter
- if inference latency exceeds threshold, reduce frame rate or switch to a lighter model
- if confidence is low on a close object, favor conservative navigation
- if telemetry fails, buffer locally and retry asynchronously

## Safety and Degradation Strategy

Recommended safe modes:

- fallback to lower FPS when load is high
- fallback from `yolov8s` to `yolov8n` when thermal or memory pressure is detected
- issue `slow_down` or `stop` when nearby detections have uncertain geometry
- disable video artifact generation on edge devices during live operation

## Latency Budget Thinking

Example real-time budget for a 10 FPS target:

- frame acquisition and decode: 5 to 10 ms
- low-light preprocessing: 2 to 8 ms
- inference: 20 to 50 ms depending on hardware and model
- geometry and navigation: less than 2 ms
- serialization and response: 1 to 3 ms

Design implication:

- inference is the dominant term
- preprocessing must be conditional or very efficient
- long video jobs should not share the same worker path as live frame inference

## Data and Model Lineage Design

For each trained model, the system should record:

- dataset version
- annotation guideline version
- label taxonomy version
- camera calibration assumptions
- training config hash
- code commit SHA
- benchmark profile
- low-light study results

This lineage is essential for:

- reproducibility
- rollback
- debugging field failures
- compliance with internal release discipline

## Monitoring Hooks in the Design

Every request or frame should ideally emit:

- request ID or frame ID
- model version
- inference latency
- preprocessing path used
- object count
- high-risk object count
- navigation action
- device utilization snapshot

These metrics feed:

- reliability dashboards
- capacity planning
- post-incident investigation
- drift and dataset gap analysis

## Design Review Summary

This project’s structure is strong because it already separates:

- dataset engineering
- inference orchestration
- geometry estimation
- navigation adaptation
- evaluation and deployment

To reach production scale, the main additions are not conceptual rewrites. They are platform additions around:

- artifact management
- telemetry
- autoscaling
- observability
- rollout control
- fleet-level data feedback loops
