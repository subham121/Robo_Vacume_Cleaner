"""Low-light enhancement and simulation utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np


LOGGER = logging.getLogger(__name__)


def brightness_score(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def is_low_light(image_bgr: np.ndarray, threshold: float = 65.0) -> bool:
    return brightness_score(image_bgr) < threshold


def adjust_gamma(image_bgr: np.ndarray, gamma: float = 1.8) -> np.ndarray:
    inv_gamma = 1.0 / max(gamma, 1e-6)
    table = np.array([(index / 255.0) ** inv_gamma * 255 for index in range(256)]).astype(
        "uint8"
    )
    return cv2.LUT(image_bgr, table)


def apply_clahe(image_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
    enhanced_l = clahe.apply(l_channel)
    return cv2.cvtColor(cv2.merge((enhanced_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


def equalize_luminance(image_bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    y_channel, cr_channel, cb_channel = cv2.split(ycrcb)
    y_eq = cv2.equalizeHist(y_channel)
    return cv2.cvtColor(cv2.merge((y_eq, cr_channel, cb_channel)), cv2.COLOR_YCrCb2BGR)


def denoise_color(image_bgr: np.ndarray, h: float = 8.0) -> np.ndarray:
    return cv2.fastNlMeansDenoisingColored(image_bgr, None, h, h, 7, 21)


def simulate_low_light(
    image_bgr: np.ndarray,
    gamma: float = 2.4,
    noise_sigma: float = 12.0,
    contrast_scale: float = 0.75,
) -> np.ndarray:
    dark = adjust_gamma(image_bgr, gamma=gamma)
    dark = cv2.convertScaleAbs(dark, alpha=contrast_scale, beta=-18)
    noise = np.random.normal(0, noise_sigma, image_bgr.shape).astype(np.float32)
    noisy = np.clip(dark.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


@dataclass(slots=True)
class LowLightEnhancer:
    method: str = "gamma_clahe_denoise"
    brightness_threshold: float = 65.0

    def enhance(self, image_bgr: np.ndarray) -> np.ndarray:
        if self.method == "raw":
            return image_bgr
        if self.method == "gamma":
            return adjust_gamma(image_bgr)
        if self.method == "clahe":
            return apply_clahe(image_bgr)
        if self.method == "equalize":
            return equalize_luminance(image_bgr)
        if self.method == "gamma_clahe":
            return apply_clahe(adjust_gamma(image_bgr))
        if self.method == "gamma_clahe_denoise":
            return denoise_color(apply_clahe(adjust_gamma(image_bgr)))
        raise ValueError(f"Unsupported low-light enhancement method: {self.method}")

    def maybe_enhance(self, image_bgr: np.ndarray, auto_detect: bool = True) -> np.ndarray:
        if not auto_detect or is_low_light(image_bgr, threshold=self.brightness_threshold):
            LOGGER.debug("Applying low-light enhancement method=%s", self.method)
            return self.enhance(image_bgr)
        return image_bgr
