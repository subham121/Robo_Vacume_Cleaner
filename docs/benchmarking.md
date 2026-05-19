# Benchmarking

## Goals

Measure both perception quality and deployment viability.

This project tracks:

- detection quality
- latency
- FPS
- CPU utilization
- memory usage
- export readiness for edge inference

## Accuracy Metrics

From Ultralytics validation:

- `mAP50`
- `mAP50-95`
- `precision`
- `recall`
- derived `F1`
- per-class metrics and confusion plots from the Ultralytics run directory

## Runtime Metrics

From [src/robotic_vacuum_ai/evaluation/benchmark.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/evaluation/benchmark.py):

- mean latency in milliseconds
- FPS
- CPU utilization
- RSS memory
- backend and precision comparison

## Suggested Scenarios

### CPU baseline

- backend: PyTorch or ONNX Runtime
- precision: FP32
- target: laptop CPU or mini-PC

### GPU workstation

- backend: PyTorch FP16
- target: rapid experimentation and reference maximum throughput

### Jetson-like simulation

- use `yolov8n`
- reduce image size if needed
- compare FP16 and ONNX exports
- cap CPU threads and run smaller batch sizes for realistic constraints

### Low-resource stress test

- dark frames
- small obstacles
- motion blur
- multiple simultaneous objects

## Model Comparison Guidance

| Model | Expected Strength | Expected Weakness | Best Use |
|---|---|---|---|
| YOLOv8n | fastest, smallest, edge friendly | lowest absolute recall on tiny objects | embedded deployment |
| YOLOv8s | better recall with moderate cost | slower than nano | practical default |
| YOLOv8m | best accuracy in many cases | heavier memory and latency | offline study or stronger GPU edge box |

## Accuracy vs Speed Tradeoff

Recommended decision rule:

- choose the smallest model that preserves acceptable recall on safety-critical classes
- treat `pet`, `human_foot`, `charging_cable`, and `water_spill` as deployment gates
- accept lower precision more readily than lower recall for collision-avoidance classes

## Commands

```bash
rvac evaluate --config configs/evaluation/benchmark.yaml
rvac benchmark --config configs/evaluation/benchmark.yaml
```

## Reports

Generated artifacts typically include:

- `reports/evaluation/evaluation_summary.json`
- `reports/evaluation/benchmark/benchmark_results.csv`
- `reports/evaluation/benchmark/benchmark_latency_fps.png`
- Ultralytics validation plots under the run save directory

## Failure Analysis Protocol

After validation, review:

- false positives from shadows, reflections, and furniture texture
- false negatives for tiny deformable objects
- low-light misses
- occlusion misses
- motion blur misses

If metadata per scene is available, summarize failures with:

- [src/robotic_vacuum_ai/evaluation/error_analysis.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/evaluation/error_analysis.py)
