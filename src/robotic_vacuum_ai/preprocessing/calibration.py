"""Camera calibration utilities."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from robotic_vacuum_ai.utils.config import load_yaml
from robotic_vacuum_ai.utils.schemas import CameraIntrinsics


def estimate_focal_length_px(image_size_px: int, field_of_view_deg: float) -> float:
    half_fov_rad = math.radians(field_of_view_deg / 2.0)
    return (image_size_px / 2.0) / math.tan(half_fov_rad)


def load_camera_intrinsics(config_path: str | Path) -> CameraIntrinsics:
    payload = load_yaml(config_path)["camera"]
    return CameraIntrinsics(**payload)


def camera_matrix(intrinsics: CameraIntrinsics) -> np.ndarray:
    return np.array(
        [
            [intrinsics.fx, 0.0, intrinsics.cx],
            [0.0, intrinsics.fy, intrinsics.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
