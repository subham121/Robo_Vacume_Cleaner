# Production Scalability and Monitoring

## Scope

This document explains how to scale and monitor the project at a production level.

It is intentionally split into two views:

1. what the current repository already enables
2. what a real production system should add for fleet-scale robustness

## What the Current Repository Already Has

Implemented today:

- a clean inference pipeline abstraction
- runtime benchmarking hooks
- structured prediction outputs
- configurable model/runtime settings
- a FastAPI service boundary
- experiment tracking hooks
- evaluation report generation

Not yet fully implemented, but strongly recommended for production:

- distributed observability stack
- autoscaling policy
- model registry
- centralized alerting
- frame-level tracing across services
- drift and data-quality monitors

## Real-Time Scalability Model

For a robotics perception system, scalability is not only about more QPS. It has four distinct dimensions:

1. frame-rate scalability
2. device-fleet scalability
3. experiment/training scalability
4. observability scalability

## 1. Frame-Rate Scalability

### The core challenge

A robot camera can produce frames continuously, but not every frame needs full heavy inference at maximum resolution if system load rises.

### Practical scaling levers

- reduce input FPS under load
- increase `frame_stride`
- switch from `yolov8s` or `yolov8m` to `yolov8n`
- reduce input image size
- enable FP16 inference
- export to ONNX or TensorRT for optimized runtimes
- disable optional artifact generation like annotated video writing during live operation

### Dynamic policy example

If p95 inference latency exceeds the real-time budget for several seconds:

- first reduce frame submission frequency
- then reduce image size
- then switch model variant
- then enter conservative navigation mode if risk classes are present

This is a better production pattern than simply letting the request queue grow forever.

## 2. Device-Fleet Scalability

### Single robot vs fleet

A single robot can run inference locally. A fleet introduces:

- remote telemetry collection
- model version management
- device health tracking
- rollout safety
- dataset feedback loops from field failures

### Recommended fleet architecture

- edge inference stays on-device
- telemetry is pushed asynchronously to a cloud backend
- only selected frames, failures, or sampled clips are uploaded
- cloud retraining is driven by telemetry, not by synchronous robot-to-cloud inference

### Why edge-first is usually correct

- lower latency
- works without internet
- protects privacy
- avoids cloud inference cost for every frame

## 3. Training Scalability

### Training bottlenecks

- data download and conversion
- image storage and throughput
- experiment orchestration
- artifact storage
- result comparison across many runs

### Recommended production practices

- store training data in object storage or a versioned data lake
- version dataset manifests
- run experiments on a scheduled training platform
- persist artifacts and metrics centrally
- enforce config-based experiments only

### Parallel experimentation

Useful parallel lanes:

- model-size comparison
- low-light augmentation variants
- enhancement-preprocessing comparisons
- per-home domain-adaptation studies

## 4. Observability Scalability

As the number of robots or inference requests increases, observability itself becomes a scaling challenge.

You need sampling, aggregation, and tiered retention.

### Recommended retention model

- high-cardinality traces: short retention
- aggregated metrics: long retention
- selected failure frames: medium retention
- raw logs: structured, indexed, and filtered

## Latency and Throughput SLOs

Recommended service-level objectives:

- p50 inference latency
- p95 inference latency
- frame drop rate
- error rate
- high-risk object detection recall on validation benchmarks
- uptime of inference service

Example deployment SLOs:

- p95 single-frame inference below 100 ms on target hardware
- live stream frame drop rate below 2%
- API error rate below 0.5%
- no silent model version mismatch across fleet

## Monitoring Stack Design

A production system should monitor four layers:

1. infrastructure
2. service runtime
3. model behavior
4. business/robotics behavior

## Infrastructure Monitoring

Track:

- CPU utilization
- GPU utilization
- GPU memory
- RAM
- disk utilization
- disk IO
- thermal throttling
- network latency and packet loss

Why this matters:

- thermal or memory pressure can silently degrade FPS
- robotics hardware often has tighter sustained-performance constraints than servers

## Service Runtime Monitoring

Track:

- request count
- successful response count
- error count by endpoint
- p50, p95, p99 latency
- WebSocket session count
- average frame decode time
- preprocessing time
- inference time
- postprocessing time
- response serialization time

Suggested metric names:

- `rvac_api_requests_total`
- `rvac_api_errors_total`
- `rvac_inference_latency_ms`
- `rvac_preprocess_latency_ms`
- `rvac_postprocess_latency_ms`
- `rvac_active_streams`

## Model Behavior Monitoring

Track:

- average confidence
- average detections per frame
- class distribution
- high-risk object frequency
- low-light enhancement activation rate
- unknown or empty-scene rate
- disagreement rate between raw and enhanced modes if dual-run sampling is enabled

Why this matters:

- infrastructure can look healthy while the model silently drifts

### Drift signals

Potential drift indicators:

- sudden increase in `floor_clutter`
- collapse in `charging_cable` detections
- large shift in confidence distribution
- high no-detection rate in scenes known to contain obstacles
- strong difference between day and night performance

## Robotics/Business Monitoring

Track:

- stop events per hour
- avoid-obstacle actions per room traversal
- false-stop rate from human review or simulator labeling
- near-collision or recovery events
- navigation override rate
- user complaint rate tied to perception failures

Why it matters:

- the true product objective is not just mAP
- it is safe and effective cleaning behavior

## Logging Strategy

### Log structure

Every structured log event should ideally contain:

- timestamp
- robot ID or device ID
- source ID or frame ID
- request ID
- model version
- endpoint
- latency fields
- detected classes
- risk summary
- navigation action
- error details if any

### Log categories

- operational logs
- model decision logs
- error logs
- audit or rollout logs

### Production recommendation

- use JSON logs
- avoid free-form multi-line logs in production ingestion pipelines
- redact or avoid storing full raw frames unless policy allows it

## Tracing Strategy

If the system becomes multi-service, use distributed tracing.

Typical span layout:

- `request.decode`
- `preprocess.low_light`
- `inference.yolo`
- `postprocess.geometry`
- `navigation.policy`
- `telemetry.publish`

Why tracing helps:

- it identifies which stage causes latency regressions
- it supports postmortems for intermittent slowdowns

## Alerting Strategy

Alerts should be grouped by severity.

### Page-worthy alerts

- inference service unavailable
- p95 latency far above safety threshold
- repeated camera read failures
- model failed to load after deployment
- telemetry backlog growing uncontrollably

### Ticket-worthy alerts

- confidence drift over several hours or days
- increased false-stop rate
- low-light enhancement activation spike
- benchmark regression on deployment candidate

## Capacity Planning

Capacity planning needs to consider:

- model size
- target FPS
- average simultaneous streams
- worst-case dark-scene preprocessing overhead
- thermal throttling after long runtime

### Practical planning loop

1. benchmark each candidate model on target hardware
2. record sustained, not just burst, performance
3. include low-light preprocessing cost
4. include telemetry overhead
5. reserve headroom for software updates and drift in field conditions

## Scaling Patterns by Deployment Mode

### Edge-only robot

Best strategy:

- optimize model size
- minimize extra services
- log locally and upload asynchronously

### Edge plus local gateway

Best strategy:

- batch telemetry uploads
- centralize household or site-level dashboards
- offload heavy analytics from each robot

### Cloud simulation platform

Best strategy:

- use autoscaled inference pods
- separate live traffic from bulk video analysis jobs
- use work queues for long-running file inference

## Monitoring the Training Side

Training observability should include:

- dataset version used
- class balance
- training and validation loss curves
- mAP history
- run duration
- checkpoint size
- GPU memory usage
- final benchmark metrics

Recommended gate before release:

- no deployment candidate is promoted without:
  - benchmark evidence
  - low-light slice evaluation
  - safety-class review
  - regression comparison with previous production model

## Rollout Strategy

Recommended promotion flow:

1. offline validation
2. benchmark on target hardware
3. simulator validation
4. canary on a small subset of devices
5. monitor latency, action distribution, and failure events
6. promote gradually

Rollback triggers:

- latency regression
- confidence collapse
- spike in stop events
- spike in missed hazards or human overrides

## What to Instrument First in This Repository

If evolving this repo next, instrument these first:

1. per-stage latency in `YoloV8PerceptionPipeline`
2. request counters and error counters in FastAPI
3. enhancement activation rate in low-light preprocessing
4. class-distribution and action-distribution summaries
5. model version and config hash in every API response log

## Senior-Level Takeaway

Production scalability for this project is not just “make inference faster.”

It is the disciplined combination of:

- latency control
- resource-aware degradation
- fleet-safe rollout design
- telemetry-rich observability
- dataset and model lineage
- business-level feedback from actual navigation outcomes

That is what turns a good computer vision demo into a real robotics perception product.
