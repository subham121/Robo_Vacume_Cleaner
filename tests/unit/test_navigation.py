from robotic_vacuum_ai.navigation_interface.controller import MockNavigationController
from robotic_vacuum_ai.utils.schemas import BoundingBox, Detection, RelativePosition


def test_navigation_controller_stops_for_close_pet() -> None:
    detection = Detection(
        label="pet",
        confidence=0.98,
        bbox=BoundingBox(0, 0, 10, 10),
        distance_cm=40.0,
        relative_position=RelativePosition(x=0.0, y=0.4),
    )
    controller = MockNavigationController()
    detection.risk_level = controller.risk_level(detection)
    command = controller.decide([detection])

    assert detection.risk_level == "critical"
    assert command.action == "stop"
