# Deployment

## Local Environment

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,dataset]"
```

Run the API:

```bash
rvac serve --host 0.0.0.0 --port 8000
```

## Docker

### CPU image

```bash
docker compose --profile cpu up --build
```

### GPU image

```bash
docker compose --profile gpu up --build
```

Relevant files:

- [Dockerfile](/Users/subhasishmishra/Robo_Vacume_Cleaner/Dockerfile)
- [docker/Dockerfile.gpu](/Users/subhasishmishra/Robo_Vacume_Cleaner/docker/Dockerfile.gpu)
- [docker-compose.yml](/Users/subhasishmishra/Robo_Vacume_Cleaner/docker-compose.yml)

## Export for Edge Inference

Export ONNX:

```bash
rvac export --config configs/inference/runtime.yaml --format onnx
```

Potential next deployment steps:

- TensorRT engine build on NVIDIA edge hardware
- FP16 export for throughput
- INT8 calibration when representative floor scenes are available

## Edge Optimization Checklist

- start with `yolov8n`
- validate `imgsz` against tiny-object recall
- enable FP16 where hardware supports it
- benchmark preprocessing overhead before always-on enhancement
- export ONNX for runtime portability
- compare PT vs ONNX latency on the target device

## Operational Considerations

- persist camera calibration per hardware revision
- version label taxonomy with the model checkpoint
- benchmark separately for day and low-light deployments
- maintain a holdout test set with never-seen homes or rooms
