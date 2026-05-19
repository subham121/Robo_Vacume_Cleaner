"""Shared dataclasses for predictions, geometry, and navigation payloads."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(slots=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, self.y2)

    def to_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


@dataclass(slots=True)
class RelativePosition:
    x: float
    y: float


@dataclass(slots=True)
class Detection:
    label: str
    confidence: float
    bbox: BoundingBox
    distance_cm: float | None = None
    relative_position: RelativePosition | None = None
    risk_level: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["bbox"] = self.bbox.to_list()
        if self.relative_position is not None:
            payload["relative_position"] = asdict(self.relative_position)
        return payload


@dataclass(slots=True)
class NavigationCommand:
    action: str
    reason: str
    blocking: bool
    targets: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class FramePrediction:
    source_id: str
    image_width: int
    image_height: int
    objects: list[Detection]
    command: NavigationCommand | None = None
    model_name: str | None = None
    latency_ms: float | None = None
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "model_name": self.model_name,
            "latency_ms": self.latency_ms,
            "timestamp_utc": self.timestamp_utc,
            "objects": [item.to_dict() for item in self.objects],
            "command": self.command.to_dict() if self.command else None,
        }


@dataclass(slots=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    image_width: int
    image_height: int
    horizontal_fov_deg: float | None = None
    vertical_fov_deg: float | None = None
    mounting_height_cm: float = 8.0
    pitch_deg: float = 8.0


@dataclass(slots=True)
class ObjectSizePrior:
    width_cm: float
    height_cm: float
    depth_cm: float | None = None
    ground_contact: bool = True
    stop_priority: int = 2


@dataclass(slots=True)
class BenchmarkSample:
    backend: str
    precision: str
    latency_ms: float
    fps: float
    cpu_percent: float
    memory_mb: float
    gpu_memory_mb: float | None = None
