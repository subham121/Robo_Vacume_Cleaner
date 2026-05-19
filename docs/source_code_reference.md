# Source Code Reference

## Purpose of This Document

This document is the detailed code walkthrough for the entire repository. It explains what each package, file, class, and function does, how the modules interact, which configs they depend on, and where the extension points are.

The goal is to make the codebase understandable from three perspectives:

1. implementation detail for engineers editing the code
2. architecture clarity for reviewers and interviewers
3. operational clarity for anyone turning the project into a real product

## Codebase Layers

The repository is intentionally organized as a layered ML product:

- `utils/`: shared config, path, logging, and schema primitives
- `data/`: dataset ingestion, conversion, validation, and duplicate detection
- `preprocessing/`: low-light enhancement and camera calibration helpers
- `geometry/`: approximate monocular distance and relative coordinate estimation
- `navigation_interface/`: risk scoring and simulated navigation decisions
- `inference/`: online model loading, prediction, annotation, and stream handling
- `training/`: experiment config loading, low-light dataset generation, training, and tuning
- `evaluation/`: quality metrics, runtime benchmarks, and report generation
- `deployment/`: FastAPI service for online inference
- `cli.py`: user-facing workflow entry point

## Dependency Flow

```mermaid
flowchart TD
    A["utils"] --> B["data"]
    A --> C["preprocessing"]
    A --> D["geometry"]
    A --> E["navigation_interface"]
    A --> F["training"]
    A --> G["inference"]
    A --> H["evaluation"]
    C --> G
    D --> G
    E --> G
    F --> H
    G --> I["deployment"]
    G --> H
    B --> F
    B --> H
    J["cli.py"] --> B
    J --> F
    J --> H
    J --> G
    J --> I
```

## Root Package

### `src/robotic_vacuum_ai/__init__.py`

Role:

- defines the package version
- marks `robotic_vacuum_ai` as an importable package

Why it matters:

- lightweight versioning is useful when packaging models, APIs, and experiment artifacts together

### `src/robotic_vacuum_ai/cli.py`

Role:

- provides the main operator interface for data prep, validation, training, tuning, evaluation, benchmarking, export, and serving

Core functions:

- `_print_json`: standardizes CLI JSON output
- `build_parser`: defines subcommands and their arguments
- `main`: dispatches each command to the correct subsystem

Important design choices:

- the CLI is thin and delegates real logic to package modules
- this separation keeps the command surface stable while allowing internal modules to evolve
- every operational workflow can be automated in CI or shell scripts through a single entry point

Subcommands:

- `prepare-data`
- `validate-data`
- `train`
- `tune`
- `evaluate`
- `benchmark`
- `export`
- `serve`

Production relevance:

- a thin CLI is easier to test than business logic embedded in shell scripts
- one command interface supports local development, scheduled jobs, and CI runners

## `utils` Package

### `src/robotic_vacuum_ai/utils/config.py`

Role:

- central YAML loading and writing
- recursive config merging for inherited training configs

Functions:

- `load_yaml(path)`: loads a YAML file, resolves relative paths from the project root, and ensures a mapping payload
- `dump_yaml(path, payload)`: writes YAML to disk, creating directories as needed
- `deep_merge(base, override)`: recursively merges nested dictionaries

Why this matters:

- config inheritance is critical for clean experiment management
- YAML is the contract between code and operations

Failure modes:

- non-mapping YAML documents raise `ValueError`
- bad relative paths fail early through project-root resolution

### `src/robotic_vacuum_ai/utils/logging.py`

Role:

- central logging setup for CLI, API, and offline workflows

Function:

- `setup_logging(level="INFO", log_dir=None)`

Behavior:

- configures stdout logging
- optionally writes a file log
- reuses the root logger if already configured

Production note:

- this is a good single place to later add JSON logging or correlation IDs

### `src/robotic_vacuum_ai/utils/paths.py`

Role:

- resolves the project root and canonical directories

Classes and functions:

- `ProjectPaths`: frozen dataclass with root, configs, data, docs, experiments, models, reports
- `find_project_root(start=None)`: walks upward until `pyproject.toml` is found
- `get_project_paths(start=None)`: returns normalized repository paths

Why this matters:

- many scripts break when run from different working directories
- explicit root detection avoids brittle relative path assumptions

### `src/robotic_vacuum_ai/utils/schemas.py`

Role:

- defines the shared runtime data model used across inference, geometry, navigation, and benchmarking

Key classes:

- `BoundingBox`
- `RelativePosition`
- `Detection`
- `NavigationCommand`
- `FramePrediction`
- `CameraIntrinsics`
- `ObjectSizePrior`
- `BenchmarkSample`

Detailed behavior:

- `BoundingBox` provides derived geometric properties such as width, height, center, and bottom-center
- `Detection` stores class label, score, box, distance, coordinates, risk, and metadata
- `FramePrediction` is the top-level structured output contract for inference APIs
- `CameraIntrinsics` stores pinhole-camera assumptions and mounting geometry
- `ObjectSizePrior` stores class-level physical size priors used by distance estimation
- `BenchmarkSample` stores runtime benchmark results in a portable structure

Why this is a strong design decision:

- schemas prevent the training code, inference code, and API code from inventing separate object formats
- downstream integrations can rely on a stable structure

## `data` Package

### `src/robotic_vacuum_ai/data/annotation.py`

Role:

- implements YOLO annotation parsing and serialization

Primary class:

- `YoloAnnotation`

Methods:

- `from_line(raw_line)`: parses one YOLO-format row
- `from_bbox(class_id, bbox, image_width, image_height)`: converts pixel-space box to normalized YOLO format
- `to_line()`: serializes to YOLO text row
- `to_bbox(image_width, image_height)`: converts normalized coordinates back to pixel-space box

Utility functions:

- `read_yolo_label_file(path)`
- `write_yolo_label_file(path, annotations)`

Why it matters:

- this is the lowest-level annotation contract for training data
- correctness here directly affects model quality

### `src/robotic_vacuum_ai/data/public_datasets.py`

Role:

- defines the registry format for public datasets used by the project

Primary class:

- `PublicDatasetSpec`

Methods:

- `from_dict(payload)`: converts YAML entry to dataclass
- `resolved_paths(project_root=None)`: converts configured relative paths into absolute ones

Functions:

- `load_public_dataset_specs(config_path)`: loads dataset specs and output split config
- `export_public_dataset_manifest(datasets, output_path)`: writes a dataset manifest snapshot

Design value:

- dataset sources are treated as structured project metadata, not ad hoc comments

### `src/robotic_vacuum_ai/data/converters.py`

Role:

- converts heterogeneous source datasets into the unified YOLO training format

Key class:

- `ConversionStats`: counts images and annotations seen, exported, or skipped

Functions:

- `_link_or_copy(source, destination, symlink)`: internal helper for either symlink-based or copy-based ingestion
- `convert_coco_to_yolo(...)`: reads COCO annotations and emits YOLO labels
- `ingest_yolo_source(...)`: imports an existing YOLO-layout dataset into the unified staging area

Important implementation details:

- COCO conversion applies source-to-target class mapping
- unsupported or unmapped classes are skipped intentionally
- nested YOLO source folders are flattened safely into unique target filenames
- label paths are mirrored from source image paths

Production risk addressed:

- many public datasets contain nested splits or clashing filenames
- flattening with source prefixes prevents silent overwrites

### `src/robotic_vacuum_ai/data/duplicates.py`

Role:

- finds exact duplicates and near-duplicates

Key class:

- `DuplicatePair`

Functions:

- `compute_file_sha1(path)`: exact file-level hash
- `average_hash(path, hash_size=16)`: perceptual hash using grayscale average
- `hamming_distance(hash_a, hash_b)`: similarity measure between hashes
- `detect_duplicates(image_paths, near_duplicate_threshold=6)`: finds exact and near-duplicate image pairs

Why it matters:

- near-duplicate leakage is a common hidden source of inflated validation accuracy

### `src/robotic_vacuum_ai/data/open_images.py`

Role:

- optional helper to export a focused Open Images subset through FiftyOne

Function:

- `export_open_images_subset(output_dir, classes, splits=None, max_samples=None)`

Behavior:

- loads selected classes from the FiftyOne dataset zoo
- exports them in YOLOv5/Ultralytics-friendly layout

Why it is optional:

- not every environment will want or support the `fiftyone` dependency

### `src/robotic_vacuum_ai/data/prepare_dataset.py`

Role:

- main dataset orchestration layer

Primary class:

- `PreparedDatasetSummary`

Key internal helpers:

- `_load_labels`: loads canonical class list
- `_reset_directory`: removes and recreates a directory
- `_copy_split_item`: symlink or copy helper for split outputs
- `_split_staging_set`: creates train, val, and test splits from staging assets
- `_process_dataset`: dispatches dataset conversion by source format
- `_write_ultralytics_dataset_yaml`: emits the final `dataset.yaml`

Public function:

- `prepare_unified_dataset(datasets_config_path, labels_config_path="configs/labels.yaml")`

Detailed workflow:

1. load dataset registry and label taxonomy
2. build target class-to-id mapping
3. reset staging and target split directories
4. process each public dataset according to its configured format
5. aggregate converted images and labels in a common staging area
6. shuffle and split into train, val, and test
7. emit final Ultralytics `dataset.yaml`
8. return included and skipped dataset summary

Why this is a strong engineering pattern:

- dataset preparation is deterministic, scriptable, and repeatable
- one entry point makes the data pipeline auditable

### `src/robotic_vacuum_ai/data/validation.py`

Role:

- performs dataset integrity checks before training

Primary class:

- `DatasetIssue`

Functions:

- `validate_annotation_values(label_path, class_count)`: checks class ranges and normalized coordinates
- `validate_yolo_dataset(dataset_root, class_names, duplicate_threshold=6)`: validates split directories, label presence, image integrity, and duplicates

Validation coverage:

- missing split folders
- missing label files
- invalid class IDs
- out-of-range YOLO coordinates
- zero-area boxes
- corrupt images
- exact and near duplicates

Production value:

- this is the quality gate that should run before every major experiment

## `preprocessing` Package

### `src/robotic_vacuum_ai/preprocessing/augmentations.py`

Role:

- maps project config into Ultralytics training overrides
- records non-native augmentation notes

Functions:

- `build_ultralytics_overrides(config)`: extracts the config into Ultralytics training kwargs
- `build_custom_aug_notes(config)`: returns non-native augmentation settings for documentation/tracking

Why it exists:

- isolates config translation so training code remains concise

### `src/robotic_vacuum_ai/preprocessing/calibration.py`

Role:

- camera calibration helpers

Functions:

- `estimate_focal_length_px(image_size_px, field_of_view_deg)`: estimates focal length from FOV
- `load_camera_intrinsics(config_path)`: loads `CameraIntrinsics` from config
- `camera_matrix(intrinsics)`: builds the standard 3x3 camera matrix

Use case:

- geometry modules consume intrinsics loaded here

### `src/robotic_vacuum_ai/preprocessing/low_light.py`

Role:

- low-light detection, enhancement, and synthetic dark-scene generation

Functions:

- `brightness_score(image_bgr)`: mean grayscale intensity proxy
- `is_low_light(image_bgr, threshold=65.0)`: boolean low-light decision
- `adjust_gamma(image_bgr, gamma=1.8)`: gamma-based brightening
- `apply_clahe(image_bgr, clip_limit=2.0, tile_grid_size=8)`: local contrast enhancement
- `equalize_luminance(image_bgr)`: histogram equalization on luminance
- `denoise_color(image_bgr, h=8.0)`: colored non-local means denoising
- `simulate_low_light(image_bgr, gamma=2.4, noise_sigma=12.0, contrast_scale=0.75)`: creates synthetic darker/noisier frames

Primary class:

- `LowLightEnhancer`

Methods:

- `enhance(image_bgr)`: applies the configured enhancement pipeline
- `maybe_enhance(image_bgr, auto_detect=True)`: only enhances when a brightness threshold says it is needed

Production insight:

- this module is central to the project’s night-time robustness story
- the auto-gated path reduces daytime latency overhead

## `geometry` Package

### `src/robotic_vacuum_ai/geometry/distance.py`

Role:

- estimates approximate object distance from a single RGB camera

Primary class:

- `DistanceEstimator`

Supporting class:

- `DistanceEstimate`

Functions and methods:

- `load_size_priors(labels_config_path)`: loads class size priors
- `DistanceEstimator.__init__(intrinsics, priors)`: stores camera and object-size assumptions
- `_size_based_distance(label, bbox)`: uses object prior size and pixel dimensions
- `_ground_plane_distance(bbox)`: estimates distance from bottom-of-box ground contact geometry
- `estimate(label, bbox)`: blends size-based and ground-plane estimates, clamps to a usable range

Design rationale:

- neither pure object size nor pure ground-plane geometry is robust enough alone
- blending both gives a usable heuristic for local navigation

Known limitations:

- class-size priors vary widely in the real world
- bounding-box bottom may not always align cleanly with floor contact
- liquids like `water_spill` are especially hard for monocular distance heuristics

### `src/robotic_vacuum_ai/geometry/coordinates.py`

Role:

- converts image-space detections and estimated distance into robot-relative coordinates

Primary class:

- `CoordinateEstimator`

Method:

- `estimate(bbox, distance_cm)`: computes horizontal viewing angle, lateral offset, and forward distance

Output interpretation:

- `x` is lateral displacement in meters relative to camera centerline
- `y` is forward distance in meters

Why it matters:

- navigation systems need position, not just detection scores

## `navigation_interface` Package

### `src/robotic_vacuum_ai/navigation_interface/controller.py`

Role:

- converts perception outputs into a simulated motion decision

Primary classes:

- `NavigationThresholds`
- `MockNavigationController`

Methods:

- `risk_level(detection)`: maps class and distance into low, medium, high, or critical risk
- `decide(detections)`: picks the most important obstacle and returns a navigation action
- `attach_navigation(prediction)`: annotates detections with risk and appends a command to the frame prediction

Decision policy:

- critical classes like `pet`, `human_foot`, and `water_spill` are treated aggressively
- very close obstacles force `stop`
- centered nearby obstacles can trigger `avoid_obstacle`
- lateral offset can bias `turn_left` or `turn_right`

Current scope:

- this is a deterministic mock navigation layer, not a full planner
- it is intentionally simple enough to inspect and demo while still expressing product behavior

## `inference` Package

### `src/robotic_vacuum_ai/inference/annotate.py`

Role:

- draws human-readable overlays on frames

Function:

- `annotate_frame(frame_bgr, prediction)`

Behavior:

- draws boxes
- prints label, confidence, and estimated distance
- color-codes severity by risk level
- overlays the navigation command on the frame

Use case:

- demo outputs
- qualitative debugging
- failure-case review videos

### `src/robotic_vacuum_ai/inference/export.py`

Role:

- exports trained models into deployment formats

Function:

- `export_model(runtime_config_path, export_format="onnx")`

Behavior:

- loads runtime config
- loads Ultralytics YOLO weights
- runs `model.export(...)`
- returns the exported artifact path

Why it matters:

- bridges research-time checkpoints and edge deployment artifacts

### `src/robotic_vacuum_ai/inference/pipeline.py`

Role:

- main online perception orchestration class

Primary class:

- `YoloV8PerceptionPipeline`

Initialization:

- loads runtime config
- loads YOLO model weights
- loads camera intrinsics
- loads object-size priors
- constructs distance estimator, coordinate estimator, low-light enhancer, and navigation controller
- prepares prediction kwargs such as confidence threshold, IOU threshold, image size, device, and FP16 toggle

Methods:

- `from_config(runtime_config_path)`: convenience constructor
- `_preprocess(image_bgr)`: applies low-light preprocessing when needed
- `predict_array(image_bgr, source_id="frame")`: runs inference and enriches outputs
- `predict_image(image_path)`: file-based wrapper

Detailed `predict_array` flow:

1. capture input dimensions
2. conditionally enhance low-light frames
3. run YOLO inference
4. convert each YOLO box into `BoundingBox`
5. map class IDs into string labels
6. estimate distance and relative position
7. attach metadata for debugging the distance estimate
8. package detections into `FramePrediction`
9. pass the prediction through the navigation controller

Why it is the heart of the runtime:

- every online serving path eventually depends on this class

### `src/robotic_vacuum_ai/inference/stream.py`

Role:

- batch-like utilities for video and webcam-style sources

Functions:

- `iterate_video_predictions(source, pipeline, frame_stride=1, max_frames=None)`: iterates through frames and returns prediction objects
- `save_annotated_video(source_video, output_video, pipeline, frame_stride=1, max_frames=None)`: writes an annotated video artifact

Use cases:

- local demos
- offline benchmarking on recorded robot runs
- qualitative validation for interview or portfolio presentation

## `training` Package

### `src/robotic_vacuum_ai/training/experiments.py`

Role:

- experiment config loading and config manipulation helpers

Functions:

- `load_training_config(config_path)`: supports config inheritance through an `inherits` key
- `flatten_dict(payload, prefix="")`: converts nested config dictionaries into flat dot-style parameters
- `apply_override(config, dotted_key, value)`: updates nested config fields using dot notation
- `write_experiment_record(save_dir, config, metrics)`: persists config and metric snapshot to JSON
- `experiment_output_root()`: returns the `experiments/` directory

Why it matters:

- experiment lineage is crucial in ML work
- the combination of config flattening and record writing supports reproducibility

### `src/robotic_vacuum_ai/training/low_light_dataset.py`

Role:

- builds a synthetic low-light variant of a YOLO dataset

Functions:

- `_copy_labels(source_dir, target_dir)`: copies label files to a new dataset root
- `create_low_light_dataset_variant(...)`: applies probabilistic darkening/noise to training images and emits a new dataset YAML

Detailed behavior:

- training images are darkened probabilistically
- validation and test images are always transformed to form a low-light study slice
- label files are copied without modification

Why this is useful:

- lets phase-2 training start even before a large real dark-scene dataset exists

### `src/robotic_vacuum_ai/training/tracking.py`

Role:

- experiment tracking abstraction

Primary class:

- `ExperimentTracker`

Methods:

- `start(config)`: starts an MLflow or Weights & Biases run and logs config parameters
- `log_metrics(metrics)`: logs scalar metrics
- `log_artifact(path)`: uploads artifacts such as experiment records
- `end()`: closes the tracking run

Supported backends:

- `mlflow`
- `wandb`
- no-op fallback for disabled tracking

Why it matters:

- makes tracking backend swappable without changing training code

### `src/robotic_vacuum_ai/training/trainer.py`

Role:

- top-level training runner

Primary class:

- `TrainResult`

Functions:

- `_extract_metrics(results)`: normalizes Ultralytics result objects into a metric dictionary
- `_prepare_low_light_dataset(config)`: swaps in a synthetic low-light dataset when phase-2 config enables it
- `train_from_config(config_path)`: end-to-end training entry point

Detailed `train_from_config` flow:

1. load and merge training config
2. optionally materialize a low-light dataset variant
3. create an experiment tracker
4. build Ultralytics overrides
5. load YOLO weights
6. call `model.train(...)`
7. normalize metrics
8. log metrics and experiment record
9. return save location and best checkpoint path

Strength of this implementation:

- a single function gives a reproducible training pipeline from config to artifact

### `src/robotic_vacuum_ai/training/tuning.py`

Role:

- orchestrates ablations and config variants

Functions:

- `run_config_variants(base_config_path, variants)`: writes generated configs and trains each variant
- `default_ablation_suite(base_config_path)`: returns a built-in comparison set

Built-in ablations:

- YOLOv8n FP32
- YOLOv8s FP16
- YOLOv8m FP16
- low-light raw
- low-light augmented

Why it matters:

- interview-quality projects need comparative experimentation, not one lucky run

## `evaluation` Package

### `src/robotic_vacuum_ai/evaluation/metrics.py`

Role:

- extracts and derives evaluation metrics

Functions:

- `harmonic_mean(precision, recall)`: computes F1
- `extract_validation_metrics(results)`: reads Ultralytics metrics and derives F1

Why this matters:

- downstream reporting expects clean scalar metrics

### `src/robotic_vacuum_ai/evaluation/benchmark.py`

Role:

- runtime performance benchmarking

Functions:

- `_iter_benchmark_images(image_dir)`: loads benchmark images
- `run_benchmark(evaluation_config_path, runtime_config_path="configs/inference/runtime.yaml")`: runs latency and resource measurements
- `benchmark_to_dicts(samples)`: converts benchmark dataclasses into plain dictionaries

Behavior:

- iterates over backend, device, and precision combinations
- runs warmup passes
- measures latency, FPS, CPU usage, and memory
- returns normalized `BenchmarkSample` structures

Current implementation note:

- GPU memory tracking is a placeholder field and can be expanded in production with NVML or vendor APIs

### `src/robotic_vacuum_ai/evaluation/error_analysis.py`

Role:

- summarizes structured failure metadata

Primary class:

- `FailureSummary`

Functions:

- `summarize_failures(metadata_csv)`: groups failures by outcome, lighting, occlusion, and motion blur
- `failure_summary_to_markdown(summary)`: renders a human-readable markdown report

Why it matters:

- great ML systems are improved through failure slicing, not aggregate metrics alone

### `src/robotic_vacuum_ai/evaluation/reports.py`

Role:

- writes machine-readable and human-readable benchmark outputs

Functions:

- `write_json_report(path, payload)`
- `write_benchmark_reports(samples, output_dir)`

Artifacts produced:

- JSON summary
- CSV benchmark table
- scatter plot of latency versus FPS

Value:

- separates evaluation logic from visualization and artifact persistence

### `src/robotic_vacuum_ai/evaluation/runner.py`

Role:

- joins model validation and runtime benchmarking into one workflow

Function:

- `evaluate_model(evaluation_config_path, runtime_config_path="configs/inference/runtime.yaml")`

Detailed flow:

1. load evaluation and runtime configs
2. load the configured model weights
3. run Ultralytics validation on the chosen split
4. extract core metrics
5. run benchmark comparisons
6. write summary and benchmark artifacts
7. return a consolidated evaluation payload

Why it matters:

- performance claims must combine accuracy and runtime behavior

## `deployment` Package

### `src/robotic_vacuum_ai/deployment/api.py`

Role:

- exposes the perception pipeline through FastAPI

Primary model:

- `VideoSourceRequest`

Key function:

- `create_app()`

Internal helper:

- `_decode_image_bytes(image_bytes)`: decodes uploaded image bytes into OpenCV format

Endpoints:

- `GET /healthz`
- `POST /v1/inference/image`
- `POST /v1/inference/video`
- `POST /v1/inference/source`
- `WS /ws/predict`

Detailed behavior:

- loads runtime config from environment or defaults
- constructs the `YoloV8PerceptionPipeline` at startup
- accepts multipart files for image and video inference
- supports source-based inference for webcam, RTSP, or video paths
- supports a WebSocket loop for real-time frames
- cleans up temporary uploaded video files

Current strength:

- the API is compact and directly mapped to the core pipeline

Future production needs:

- request authentication
- rate limiting
- concurrency and backpressure controls
- explicit worker pool management
- richer telemetry and health probes

## Configuration Files

These are not in `src/`, but they are part of the executable code contract.

### `configs/labels.yaml`

Contains:

- canonical project label list
- class size priors
- example mappings from public datasets to project labels

Used by:

- dataset preparation
- distance estimation
- runtime label semantics

### `configs/camera.yaml`

Contains:

- focal lengths
- principal point
- field of view
- camera mounting height
- camera pitch

Used by:

- calibration loading
- distance estimation
- coordinate estimation

### `configs/public_datasets.yaml`

Contains:

- public dataset registry
- source URLs
- local paths
- target class subsets
- train/val/test split strategy

Used by:

- dataset preparation pipeline

### `configs/training/base_yolov8n.yaml`

Contains:

- phase-1 base training experiment
- YOLO weights
- augmentation settings
- optimization hyperparameters
- evaluation thresholds

### `configs/training/low_light.yaml`

Contains:

- inherited phase-2 training config
- low-light dataset generation parameters
- enhancement comparison settings

### `configs/inference/runtime.yaml`

Contains:

- model path and thresholds
- camera references
- low-light preprocessing mode
- navigation thresholds
- streaming options

### `configs/evaluation/benchmark.yaml`

Contains:

- evaluation split and thresholds
- benchmark devices, precisions, and backends
- export targets

### `configs/deployment/api.yaml`

Contains:

- API metadata
- port and frame-limit defaults

## Tests

### `tests/unit/test_annotation.py`

Verifies:

- YOLO annotation conversion round-trip behavior

### `tests/unit/test_duplicates.py`

Verifies:

- exact duplicate detection

### `tests/unit/test_geometry.py`

Verifies:

- distance estimation produces sane positive values
- coordinate estimation produces plausible forward and lateral positions

### `tests/unit/test_low_light.py`

Verifies:

- enhancement preserves image shape
- synthetic low-light generation reduces brightness

### `tests/unit/test_navigation.py`

Verifies:

- close pet detections trigger a stop command

### `tests/integration/test_api_contract.py`

Verifies:

- the image inference endpoint returns the expected response structure
- the API layer can be exercised with a dummy pipeline

Why these tests matter:

- unit tests validate the most failure-prone local logic
- the integration test validates the external serving contract

## End-to-End Workflow Reference

### Data preparation flow

- CLI calls `prepare_unified_dataset`
- dataset config and label taxonomy are loaded
- public datasets are converted or imported into a staging set
- staging set is split into train, val, and test
- Ultralytics dataset YAML is generated

### Training flow

- CLI calls `train_from_config`
- training config is inherited and merged
- low-light variant is optionally synthesized
- tracker is started
- Ultralytics training begins
- metrics and records are persisted

### Evaluation flow

- CLI calls `evaluate_model`
- model validation metrics are computed
- runtime benchmarks are run
- summary reports are written

### Inference flow

- API startup constructs `YoloV8PerceptionPipeline`
- request data is decoded into OpenCV images
- low-light preprocessing is applied when required
- YOLO inference runs
- distance and position are estimated
- navigation decision is attached
- structured JSON is returned

## Extension Points

High-value next engineering steps:

- replace heuristic distance estimation with a learned monocular depth component or fused depth sensor
- add true model registry support for versioned deployment artifacts
- add Prometheus-style telemetry for the API and benchmark pipelines
- add asynchronous request batching for higher-throughput inference servers
- store experiment results and dataset lineage in a formal metadata store
- add explicit domain-adaptation workflows for home-specific fine-tuning

## What Is Already Implemented vs What Is Planned

Implemented now:

- modular code structure
- dataset preparation
- annotation validation
- low-light preprocessing
- heuristic distance and coordinate estimation
- FastAPI service
- YOLO training and evaluation orchestration
- experiment tracking hooks
- ONNX export
- unit and integration test scaffolding

Planned or recommended for a fuller production stack:

- horizontal multi-instance API deployment
- centralized model registry
- message-broker-based real-time ingestion
- distributed tracing and service mesh observability
- live drift monitoring and automated rollback policies
