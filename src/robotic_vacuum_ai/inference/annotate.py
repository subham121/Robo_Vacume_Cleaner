"""Frame visualization helpers."""

from __future__ import annotations

import cv2
import numpy as np

from robotic_vacuum_ai.utils.schemas import FramePrediction


def annotate_frame(frame_bgr: np.ndarray, prediction: FramePrediction) -> np.ndarray:
    annotated = frame_bgr.copy()
    for detection in prediction.objects:
        x1, y1, x2, y2 = map(int, detection.bbox.to_list())
        label_text = f"{detection.label} {detection.confidence:.2f}"
        if detection.distance_cm is not None:
            label_text += f" {detection.distance_cm:.0f}cm"
        color = (30, 220, 80)
        if detection.risk_level in {"critical", "high"}:
            color = (30, 30, 220)
        elif detection.risk_level == "medium":
            color = (0, 180, 240)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            label_text,
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    if prediction.command is not None:
        cv2.putText(
            annotated,
            f"Command: {prediction.command.action}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated
