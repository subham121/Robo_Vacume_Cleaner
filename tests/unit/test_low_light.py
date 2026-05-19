import numpy as np

from robotic_vacuum_ai.preprocessing.low_light import LowLightEnhancer, brightness_score, simulate_low_light


def test_low_light_enhancement_preserves_shape() -> None:
    image = np.full((32, 32, 3), 30, dtype=np.uint8)
    enhanced = LowLightEnhancer(method="gamma_clahe_denoise").enhance(image)

    assert enhanced.shape == image.shape


def test_low_light_simulation_reduces_brightness() -> None:
    image = np.full((32, 32, 3), 180, dtype=np.uint8)
    simulated = simulate_low_light(image, gamma=2.8, noise_sigma=0.0, contrast_scale=0.8)

    assert brightness_score(simulated) < brightness_score(image)
