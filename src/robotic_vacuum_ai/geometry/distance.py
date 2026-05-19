"""Approximate monocular distance estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from robotic_vacuum_ai.utils.config import load_yaml
from robotic_vacuum_ai.utils.schemas import BoundingBox, CameraIntrinsics, ObjectSizePrior


@dataclass(slots=True)
class DistanceEstimate:
    distance_cm: float
    size_based_cm: float | None
    ground_plane_cm: float | None


def load_size_priors(labels_config_path: str | Path) -> dict[str, ObjectSizePrior]:
    payload = load_yaml(labels_config_path)
    priors: dict[str, ObjectSizePrior] = {}
    for label, values in payload.get("size_priors_cm", {}).items():
        priors[label] = ObjectSizePrior(
            width_cm=float(values["width_cm"]),
            height_cm=float(values["height_cm"]),
            depth_cm=float(values["depth_cm"]) if "depth_cm" in values else None,
            ground_contact=bool(values.get("ground_contact", True)),
            stop_priority=int(values.get("stop_priority", 2)),
        )
    return priors


class DistanceEstimator:
    """Blend pinhole size cues with ground-plane geometry for low-angle cameras."""

    def __init__(self, intrinsics: CameraIntrinsics, priors: dict[str, ObjectSizePrior]) -> None:
        self.intrinsics = intrinsics
        self.priors = priors

    def _size_based_distance(self, label: str, bbox: BoundingBox) -> float | None:
        prior = self.priors.get(label)
        if prior is None:
            return None
        reference_size_cm = prior.height_cm if bbox.height >= bbox.width else prior.width_cm
        reference_pixels = max(bbox.height, bbox.width, 1.0)
        return float((self.intrinsics.fx * reference_size_cm) / reference_pixels)

    def _ground_plane_distance(self, bbox: BoundingBox) -> float | None:
        pixel_y = bbox.bottom_center[1]
        vertical_offset = pixel_y - self.intrinsics.cy
        ray_angle_rad = math.atan2(vertical_offset, self.intrinsics.fy)
        total_angle_rad = math.radians(self.intrinsics.pitch_deg) + ray_angle_rad
        if total_angle_rad <= math.radians(1.0):
            return None
        return float(self.intrinsics.mounting_height_cm / math.tan(total_angle_rad))

    def estimate(self, label: str, bbox: BoundingBox) -> DistanceEstimate:
        size_based_cm = self._size_based_distance(label, bbox)
        ground_plane_cm = self._ground_plane_distance(bbox)
        if size_based_cm is None and ground_plane_cm is None:
            distance_cm = 120.0
        elif size_based_cm is None:
            distance_cm = ground_plane_cm or 120.0
        elif ground_plane_cm is None:
            distance_cm = size_based_cm
        else:
            distance_cm = (0.65 * size_based_cm) + (0.35 * ground_plane_cm)
        distance_cm = max(5.0, min(distance_cm, 500.0))
        return DistanceEstimate(
            distance_cm=round(distance_cm, 2),
            size_based_cm=round(size_based_cm, 2) if size_based_cm is not None else None,
            ground_plane_cm=round(ground_plane_cm, 2) if ground_plane_cm is not None else None,
        )
