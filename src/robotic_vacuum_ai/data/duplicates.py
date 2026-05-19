"""Duplicate image detection utilities."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(slots=True)
class DuplicatePair:
    image_a: Path
    image_b: Path
    distance: int
    exact_match: bool


def compute_file_sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def average_hash(path: Path, hash_size: int = 16) -> np.ndarray:
    image = Image.open(path).convert("L").resize((hash_size, hash_size))
    pixels = np.asarray(image, dtype=np.float32)
    return pixels > pixels.mean()


def hamming_distance(hash_a: np.ndarray, hash_b: np.ndarray) -> int:
    return int(np.count_nonzero(hash_a != hash_b))


def detect_duplicates(
    image_paths: list[Path],
    near_duplicate_threshold: int = 6,
) -> list[DuplicatePair]:
    results: list[DuplicatePair] = []
    exact_map: dict[str, Path] = {}
    hash_map: dict[Path, np.ndarray] = {}

    for image_path in image_paths:
        sha1 = compute_file_sha1(image_path)
        if sha1 in exact_map:
            results.append(
                DuplicatePair(
                    image_a=exact_map[sha1],
                    image_b=image_path,
                    distance=0,
                    exact_match=True,
                )
            )
        else:
            exact_map[sha1] = image_path
        hash_map[image_path] = average_hash(image_path)

    image_list = list(hash_map.keys())
    for index, image_a in enumerate(image_list):
        for image_b in image_list[index + 1 :]:
            distance = hamming_distance(hash_map[image_a], hash_map[image_b])
            if 0 < distance <= near_duplicate_threshold:
                results.append(
                    DuplicatePair(
                        image_a=image_a,
                        image_b=image_b,
                        distance=distance,
                        exact_match=False,
                    )
                )
    return results
