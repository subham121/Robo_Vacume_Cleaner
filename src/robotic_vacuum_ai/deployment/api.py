"""FastAPI service for robotic vacuum perception."""

from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path
from typing import Annotated, Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from robotic_vacuum_ai.inference.pipeline import YoloV8PerceptionPipeline
from robotic_vacuum_ai.inference.stream import iterate_video_predictions
from robotic_vacuum_ai.utils.config import load_yaml


RUNTIME_CONFIG_PATH = Path(os.getenv("RVAC_RUNTIME_CONFIG", "configs/inference/runtime.yaml"))
API_CONFIG_PATH = Path(os.getenv("RVAC_API_CONFIG", "configs/deployment/api.yaml"))


class VideoSourceRequest(BaseModel):
    source: str | int = Field(..., description="RTSP URL, webcam index, or video file path.")
    frame_stride: int = Field(default=1, ge=1)
    max_frames: int = Field(default=100, ge=1)


def _decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Unable to decode image bytes.")
    return frame


def create_app() -> FastAPI:
    api_cfg: dict[str, Any] = load_yaml(API_CONFIG_PATH)["api"]
    app = FastAPI(title=api_cfg["title"], version=api_cfg["version"])

    @app.on_event("startup")
    async def startup() -> None:
        app.state.pipeline = YoloV8PerceptionPipeline.from_config(RUNTIME_CONFIG_PATH)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/inference/image")
    async def predict_image(file: Annotated[UploadFile, File(...)]) -> dict[str, Any]:
        frame = _decode_image_bytes(await file.read())
        prediction = app.state.pipeline.predict_array(frame, source_id=file.filename or "upload")
        return prediction.to_dict()

    @app.post("/v1/inference/video")
    async def predict_video(
        file: Annotated[UploadFile, File(...)],
        frame_stride: int = 1,
        max_frames: int = 50,
    ) -> dict[str, Any]:
        suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(await file.read())
            temp_path = Path(temp_file.name)

        predictions = iterate_video_predictions(
            source=str(temp_path),
            pipeline=app.state.pipeline,
            frame_stride=frame_stride,
            max_frames=max_frames,
        )
        try:
            return {
                "source": file.filename,
                "frame_count": len(predictions),
                "predictions": [prediction.to_dict() for prediction in predictions],
            }
        finally:
            temp_path.unlink(missing_ok=True)

    @app.post("/v1/inference/source")
    async def predict_source(request: VideoSourceRequest) -> dict[str, Any]:
        predictions = iterate_video_predictions(
            source=request.source,
            pipeline=app.state.pipeline,
            frame_stride=request.frame_stride,
            max_frames=request.max_frames,
        )
        return {
            "source": request.source,
            "frame_count": len(predictions),
            "predictions": [prediction.to_dict() for prediction in predictions],
        }

    @app.websocket("/ws/predict")
    async def predict_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                message = await websocket.receive()
                if "bytes" in message and message["bytes"] is not None:
                    frame = _decode_image_bytes(message["bytes"])
                elif "text" in message and message["text"] is not None:
                    frame = _decode_image_bytes(base64.b64decode(message["text"]))
                else:
                    await websocket.send_json({"error": "Unsupported websocket payload."})
                    continue
                prediction = app.state.pipeline.predict_array(frame, source_id="websocket")
                await websocket.send_json(prediction.to_dict())
        except WebSocketDisconnect:
            return

    return app


app = create_app()
