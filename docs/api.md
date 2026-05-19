# API Guide

The API is implemented in [src/robotic_vacuum_ai/deployment/api.py](/Users/subhasishmishra/Robo_Vacume_Cleaner/src/robotic_vacuum_ai/deployment/api.py).

## Endpoints

### `GET /healthz`

Health check.

### `POST /v1/inference/image`

Accepts a multipart image file and returns a structured prediction payload.

Example:

```bash
curl -X POST "http://localhost:8000/v1/inference/image" \
  -F "file=@sample.jpg"
```

### `POST /v1/inference/video`

Accepts a multipart video file and returns predictions for sampled frames.

Query parameters:

- `frame_stride`
- `max_frames`

### `POST /v1/inference/source`

Accepts JSON with a live or simulated source:

```json
{
  "source": "rtsp://localhost:8554/robotcam",
  "frame_stride": 2,
  "max_frames": 50
}
```

This endpoint also works with:

- webcam indices such as `0`
- local video paths
- RTSP simulation streams

### `WS /ws/predict`

WebSocket endpoint for real-time frame predictions.

Accepted payload:

- binary JPEG/PNG frame bytes
- base64-encoded frame string

Returned payload:

- same structured prediction schema as the image endpoint

## Response Schema

Top-level fields:

- `source_id`
- `image_width`
- `image_height`
- `model_name`
- `latency_ms`
- `timestamp_utc`
- `objects`
- `command`

Object-level fields:

- `label`
- `confidence`
- `bbox`
- `distance_cm`
- `relative_position`
- `risk_level`
- `metadata`

## Typical Client Flow

1. Capture frame from simulator or robot camera.
2. Send frame to `/v1/inference/image` or `/ws/predict`.
3. Parse object list and navigation command.
4. Feed the result into a higher-level planner.
