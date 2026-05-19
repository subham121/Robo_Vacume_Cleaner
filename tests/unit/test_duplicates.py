from pathlib import Path

from PIL import Image

from robotic_vacuum_ai.data.duplicates import detect_duplicates


def _make_image(path: Path, color: tuple[int, int, int]) -> None:
    Image.new("RGB", (32, 32), color=color).save(path)


def test_duplicate_detector_finds_exact_duplicates(tmp_path: Path) -> None:
    image_a = tmp_path / "a.png"
    image_b = tmp_path / "b.png"
    image_c = tmp_path / "c.png"
    _make_image(image_a, (255, 0, 0))
    _make_image(image_b, (255, 0, 0))
    _make_image(image_c, (0, 255, 0))

    duplicates = detect_duplicates([image_a, image_b, image_c], near_duplicate_threshold=1)

    assert any(item.exact_match for item in duplicates)
