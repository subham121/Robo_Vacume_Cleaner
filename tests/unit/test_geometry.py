from robotic_vacuum_ai.geometry.coordinates import CoordinateEstimator
from robotic_vacuum_ai.geometry.distance import DistanceEstimator
from robotic_vacuum_ai.utils.schemas import BoundingBox, CameraIntrinsics, ObjectSizePrior


def test_distance_and_coordinate_estimation() -> None:
    intrinsics = CameraIntrinsics(
        fx=900.0,
        fy=900.0,
        cx=640.0,
        cy=360.0,
        image_width=1280,
        image_height=720,
        mounting_height_cm=8.0,
        pitch_deg=8.0,
    )
    priors = {"shoe": ObjectSizePrior(width_cm=11.0, height_cm=30.0)}
    bbox = BoundingBox(540, 420, 740, 620)

    distance = DistanceEstimator(intrinsics, priors).estimate("shoe", bbox)
    position = CoordinateEstimator(intrinsics).estimate(bbox, distance.distance_cm)

    assert distance.distance_cm > 0
    assert abs(position.x) < 0.05
    assert position.y > 0
