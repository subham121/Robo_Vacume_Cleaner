from robotic_vacuum_ai.data.annotation import YoloAnnotation
from robotic_vacuum_ai.utils.schemas import BoundingBox


def test_yolo_annotation_round_trip() -> None:
    bbox = BoundingBox(10, 20, 110, 220)
    annotation = YoloAnnotation.from_bbox(class_id=3, bbox=bbox, image_width=200, image_height=400)
    restored = annotation.to_bbox(image_width=200, image_height=400)

    assert annotation.class_id == 3
    assert restored.x1 == bbox.x1
    assert restored.y1 == bbox.y1
    assert restored.x2 == bbox.x2
    assert restored.y2 == bbox.y2
