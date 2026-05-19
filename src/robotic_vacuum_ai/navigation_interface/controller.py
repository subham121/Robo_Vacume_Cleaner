"""Mock navigation controller driven by perception outputs."""

from __future__ import annotations

from dataclasses import dataclass

from robotic_vacuum_ai.utils.schemas import Detection, FramePrediction, NavigationCommand


@dataclass(slots=True)
class NavigationThresholds:
    stop_distance_cm: float = 45.0
    caution_distance_cm: float = 90.0
    lateral_clearance_cm: float = 18.0


class MockNavigationController:
    """Convert detections into human-readable simulated motion commands."""

    def __init__(self, thresholds: NavigationThresholds | None = None) -> None:
        self.thresholds = thresholds or NavigationThresholds()

    def risk_level(self, detection: Detection) -> str:
        if detection.distance_cm is None:
            return "medium"
        if detection.label in {"pet", "human_foot", "water_spill"} and detection.distance_cm <= 120:
            return "critical"
        if detection.distance_cm <= self.thresholds.stop_distance_cm:
            return "high"
        if detection.distance_cm <= self.thresholds.caution_distance_cm:
            return "medium"
        return "low"

    def decide(self, detections: list[Detection]) -> NavigationCommand:
        if not detections:
            return NavigationCommand(
                action="proceed",
                reason="No floor obstacles detected in the current frame.",
                blocking=False,
            )

        prioritized = sorted(
            detections,
            key=lambda item: (
                {"critical": 0, "high": 1, "medium": 2, "low": 3}[item.risk_level or "medium"],
                item.distance_cm or 9999,
            ),
        )
        primary = prioritized[0]
        distance_cm = primary.distance_cm or 9999
        lateral_m = primary.relative_position.x if primary.relative_position is not None else 0.0

        if primary.risk_level == "critical" or distance_cm <= self.thresholds.stop_distance_cm:
            action = "stop"
            blocking = True
        elif abs(lateral_m * 100.0) < self.thresholds.lateral_clearance_cm:
            action = "avoid_obstacle"
            blocking = False
        elif lateral_m < 0:
            action = "turn_right"
            blocking = False
        else:
            action = "turn_left"
            blocking = False

        return NavigationCommand(
            action=action,
            reason=f"{primary.label} detected at {distance_cm:.1f} cm with risk={primary.risk_level}.",
            blocking=blocking,
            targets=[primary.label],
        )

    def attach_navigation(self, prediction: FramePrediction) -> FramePrediction:
        for detection in prediction.objects:
            detection.risk_level = self.risk_level(detection)
        prediction.command = self.decide(prediction.objects)
        return prediction
