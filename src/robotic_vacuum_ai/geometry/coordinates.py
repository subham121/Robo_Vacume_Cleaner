"""Object coordinate estimation in the robot frame."""

from __future__ import annotations

import math

from robotic_vacuum_ai.utils.schemas import BoundingBox, CameraIntrinsics, RelativePosition


class CoordinateEstimator:
    """Estimate lateral and forward position from image coordinates and distance."""

    def __init__(self, intrinsics: CameraIntrinsics) -> None:
        self.intrinsics = intrinsics

    def estimate(self, bbox: BoundingBox, distance_cm: float) -> RelativePosition:
        center_x, _ = bbox.bottom_center
        horizontal_angle_rad = math.atan2(center_x - self.intrinsics.cx, self.intrinsics.fx)
        lateral_x_cm = distance_cm * math.tan(horizontal_angle_rad)
        forward_y_cm = math.sqrt(max(distance_cm**2 - lateral_x_cm**2, 0.0))
        return RelativePosition(
            x=round(lateral_x_cm / 100.0, 3),
            y=round(forward_y_cm / 100.0, 3),
        )
