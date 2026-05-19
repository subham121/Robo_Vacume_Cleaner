"""Helpers for webcam, RTSP, and video-file inference."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2

from robotic_vacuum_ai.inference.annotate import annotate_frame
from robotic_vacuum_ai.inference.pipeline import YoloV8PerceptionPipeline
from robotic_vacuum_ai.utils.schemas import FramePrediction


LOGGER = logging.getLogger(__name__)


def iterate_video_predictions(
    source: str | int,
    pipeline: YoloV8PerceptionPipeline,
    frame_stride: int = 1,
    max_frames: int | None = None,
) -> list[FramePrediction]:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    predictions: list[FramePrediction] = []
    frame_index = 0
    emitted = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % max(frame_stride, 1) == 0:
            predictions.append(pipeline.predict_array(frame, source_id=f"frame_{frame_index:06d}"))
            emitted += 1
            if max_frames is not None and emitted >= max_frames:
                break
        frame_index += 1
    capture.release()
    return predictions


def save_annotated_video(
    source_video: str | Path,
    output_video: str | Path,
    pipeline: YoloV8PerceptionPipeline,
    frame_stride: int = 1,
    max_frames: int | None = None,
) -> Path:
    source_path = Path(source_video)
    output_path = Path(output_video)
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video source: {source_path}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 20.0)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    frame_index = 0
    emitted = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % max(frame_stride, 1) == 0:
            prediction = pipeline.predict_array(frame, source_id=f"frame_{frame_index:06d}")
            writer.write(annotate_frame(frame, prediction))
            emitted += 1
            if max_frames is not None and emitted >= max_frames:
                break
        else:
            writer.write(frame)
        frame_index += 1

    capture.release()
    writer.release()
    LOGGER.info("Saved annotated video to %s", output_path)
    return output_path
