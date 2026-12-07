from __future__ import annotations

from typing import TypeAlias

import cv2
import numpy as np

ImageArray: TypeAlias = np.ndarray


def _validate_image(image: ImageArray) -> None:
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError("Image must be a 2D grayscale or 3D color NumPy array.")
    if image.size == 0:
        raise ValueError("Image cannot be empty.")
    if image.ndim == 3 and image.shape[2] not in (1, 3):
        raise ValueError("Color images must have one or three channels.")


def resize(image: ImageArray, size: int | tuple[int, int]) -> ImageArray:
    _validate_image(image)
    if isinstance(size, int):
        width = height = size
    else:
        width, height = size
    if width <= 0 or height <= 0:
        raise ValueError("Resize dimensions must be positive.")
    interpolation = cv2.INTER_AREA if width < image.shape[1] or height < image.shape[0] else cv2.INTER_CUBIC
    return cv2.resize(image, (width, height), interpolation=interpolation)


def normalize(image: ImageArray) -> ImageArray:
    _validate_image(image)
    if not np.isfinite(image).all():
        raise ValueError("Image values must be finite.")
    values = image.astype(np.float32)
    lower = float(values.min())
    upper = float(values.max())
    if upper == lower:
        return np.zeros(image.shape, dtype=np.uint8)
    scaled = (values - lower) * (255.0 / (upper - lower))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def apply_clahe(
    image: ImageArray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> ImageArray:
    _validate_image(image)
    if clip_limit <= 0 or min(tile_grid_size) <= 0:
        raise ValueError("CLAHE clip limit and tile dimensions must be positive.")

    image = normalize(image)
    if image.ndim == 2 or image.shape[2] == 1:
        grayscale = image if image.ndim == 2 else image[:, :, 0]
        return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size).apply(grayscale)

    grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size).apply(grayscale)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def preprocess_image(
    image: ImageArray,
    size: int | tuple[int, int] = 640,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> ImageArray:
    resized = resize(image, size)
    normalized = normalize(resized)
    return apply_clahe(normalized, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
