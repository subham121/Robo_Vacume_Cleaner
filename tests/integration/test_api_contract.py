import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from robotic_vacuum_ai.utils.schemas import BoundingBox, Detection, FramePrediction, RelativePosition


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    pytest.importorskip("fastapi")
    from robotic_vacuum_ai.deployment import api

    class DummyPipeline:
        def predict_array(self, image, source_id: str = "frame") -> FramePrediction:
            return FramePrediction(
                source_id=source_id,
                image_width=image.shape[1],
                image_height=image.shape[0],
                model_name="dummy.pt",
                latency_ms=3.5,
                objects=[
                    Detection(
                        label="shoe",
                        confidence=0.91,
                        bbox=BoundingBox(10, 12, 64, 84),
                        distance_cm=82.0,
                        relative_position=RelativePosition(x=-0.23, y=0.61),
                        risk_level="medium",
                    )
                ],
            )

    monkeypatch.setattr(api.YoloV8PerceptionPipeline, "from_config", lambda *_args, **_kwargs: DummyPipeline())
    with TestClient(api.app) as test_client:
        yield test_client


def test_image_endpoint_returns_prediction_contract(client: TestClient) -> None:
    frame = np.full((64, 64, 3), 127, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", frame)
    assert ok

    response = client.post(
        "/v1/inference/image",
        files={"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["objects"][0]["label"] == "shoe"
    assert payload["objects"][0]["distance_cm"] == 82.0
