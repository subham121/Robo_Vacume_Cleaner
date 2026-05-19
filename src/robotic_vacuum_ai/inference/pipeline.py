"""YOLOv8 perception pipeline."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from robotic_vacuum_ai.geometry.coordinates import CoordinateEstimator
from robotic_vacuum_ai.geometry.distance import DistanceEstimator, load_size_priors
from robotic_vacuum_ai.navigation_interface.controller import (
    MockNavigationController,
    NavigationThresholds,
)
from robotic_vacuum_ai.preprocessing.calibration import load_camera_intrinsics
from robotic_vacuum_ai.preprocessing.low_light import LowLightEnhancer
from robotic_vacuum_ai.utils.config import load_yaml
from robotic_vacuum_ai.utils.schemas import BoundingBox, Detection, FramePrediction


LOGGER = logging.getLogger(__name__)


class YoloV8PerceptionPipeline:
    """Inference wrapper that enriches YOLO boxes with distance and robot coordinates."""

    def __init__(self, runtime_config: dict[str, Any]) -> None:
        self.runtime_config = runtime_config
        model_cfg = runtime_config["model"]
        camera_cfg = runtime_config["camera"]
        preprocessing_cfg = runtime_config.get("preprocessing", {})
        navigation_cfg = runtime_config.get("navigation", {})

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - optional at test time
            raise ImportError(
                "Ultralytics is required for inference. Install project dependencies first."
            ) from exc

        self.model = YOLO(model_cfg["weights"])
        self.model_name = Path(model_cfg["weights"]).name
        self.intrinsics = load_camera_intrinsics(camera_cfg["intrinsics_config"])
        priors = load_size_priors(camera_cfg["labels_config"])
        self.distance_estimator = DistanceEstimator(self.intrinsics, priors)
        self.coordinate_estimator = CoordinateEstimator(self.intrinsics)
        self.low_light_enhancer = LowLightEnhancer(
            method=preprocessing_cfg.get("low_light_enhancement", "gamma_clahe_denoise"),
            brightness_threshold=float(preprocessing_cfg.get("low_light_brightness_threshold", 65)),
        )
        self.auto_low_light = bool(preprocessing_cfg.get("enable_auto_low_light_detection", True))
        self.navigator = MockNavigationController(
            NavigationThresholds(
                stop_distance_cm=float(navigation_cfg.get("stop_distance_cm", 45)),
                caution_distance_cm=float(navigation_cfg.get("caution_distance_cm", 90)),
                lateral_clearance_cm=float(navigation_cfg.get("lateral_clearance_cm", 18)),
            )
        )
        self.predict_kwargs = {
            "device": model_cfg.get("device", "auto"),
            "conf": model_cfg.get("conf_threshold", 0.25),
            "iou": model_cfg.get("iou_threshold", 0.5),
            "imgsz": model_cfg.get("imgsz", 960),
            "half": model_cfg.get("half", False),
            "verbose": False,
        }

    @classmethod
    def from_config(cls, runtime_config_path: str | Path) -> "YoloV8PerceptionPipeline":
        return cls(load_yaml(runtime_config_path))

    def _preprocess(self, image_bgr: np.ndarray) -> np.ndarray:
        return self.low_light_enhancer.maybe_enhance(image_bgr, auto_detect=self.auto_low_light)

    def predict_array(self, image_bgr: np.ndarray, source_id: str = "frame") -> FramePrediction:
        original_height, original_width = image_bgr.shape[:2]
        processed_frame = self._preprocess(image_bgr)
        start = time.perf_counter()
        results = self.model.predict(processed_frame, **self.predict_kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0
        result = results[0]

        detections: list[Detection] = []
        class_names = result.names
        for box in result.boxes:
            xyxy = box.xyxy[0].tolist()
            bbox = BoundingBox(*map(float, xyxy))
            class_id = int(box.cls.item())
            label = class_names[class_id]
            confidence = float(box.conf.item())
            distance = self.distance_estimator.estimate(label, bbox)
            position = self.coordinate_estimator.estimate(bbox, distance.distance_cm)
            detections.append(
                Detection(
                    label=label,
                    confidence=confidence,
                    bbox=bbox,
                    distance_cm=distance.distance_cm,
                    relative_position=position,
                    metadata={
                        "size_based_distance_cm": distance.size_based_cm,
                        "ground_plane_distance_cm": distance.ground_plane_cm,
                    },
                )
            )

        prediction = FramePrediction(
            source_id=source_id,
            image_width=original_width,
            image_height=original_height,
            objects=detections,
            model_name=self.model_name,
            latency_ms=round(latency_ms, 2),
        )
        return self.navigator.attach_navigation(prediction)

    def predict_image(self, image_path: str | Path) -> FramePrediction:
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(f"Unable to read image: {image_path}")
        return self.predict_array(frame, source_id=Path(image_path).name)
