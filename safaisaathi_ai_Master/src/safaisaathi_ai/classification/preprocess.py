"""Image loading, validation, and preprocessing utilities."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from safaisaathi_ai.classification.types import (
    ImageLoadError,
    ImageSource,
    InvalidImageError,
)

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def load_and_preprocess_image(
    source: ImageSource,
    target_size: tuple[int, int] | None = None,
    min_dimension: int = 10,
) -> Image.Image:
    """Loads an image from various input sources, validates it, and returns an RGB PIL Image.

    Supported sources:
      - str or Path: path to an image file on disk
      - bytes: raw image bytes (e.g. from an upload or API payload)
      - PIL.Image.Image: an in-memory PIL image
      - numpy.ndarray: image array with shape (H, W, 3) or (H, W)

    Raises:
      ImageLoadError: if a specified file path does not exist.
      InvalidImageError: if data is corrupted, empty, or unparseable.
    """
    if source is None:
        raise InvalidImageError("Image source cannot be None")

    img: Image.Image

    # 1. str or Path
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ImageLoadError(f"Image file not found: {path}")
        if not path.is_file():
            raise ImageLoadError(f"Image path is not a regular file: {path}")
        if path.stat().st_size == 0:
            raise InvalidImageError(f"Image file is empty (0 bytes): {path}")

        try:
            with Image.open(path) as raw_img:
                img = raw_img.convert("RGB")
        except UnidentifiedImageError as exc:
            raise InvalidImageError(f"Cannot identify image file format: {path}") from exc
        except Exception as exc:
            raise InvalidImageError(f"Failed to open image file {path}: {exc}") from exc

    # 2. bytes
    elif isinstance(source, bytes):
        if len(source) == 0:
            raise InvalidImageError("Image bytes payload is empty (0 bytes)")
        try:
            byte_stream = io.BytesIO(source)
            with Image.open(byte_stream) as raw_img:
                img = raw_img.convert("RGB")
        except UnidentifiedImageError as exc:
            raise InvalidImageError("Cannot identify image format from byte stream") from exc
        except Exception as exc:
            raise InvalidImageError(f"Failed to decode image bytes: {exc}") from exc

    # 3. PIL Image
    elif isinstance(source, Image.Image):
        try:
            if source.mode != "RGB":
                img = source.convert("RGB")
            else:
                img = source.copy()
        except Exception as exc:
            raise InvalidImageError(f"Failed to process PIL image: {exc}") from exc

    # 4. numpy array
    elif np is not None and isinstance(source, np.ndarray):
        if source.size == 0:
            raise InvalidImageError("Numpy array is empty")
        try:
            # Handle float arrays normalized in [0, 1] vs uint8 [0, 255]
            arr = source
            if np.issubdtype(arr.dtype, np.floating):
                arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            elif arr.dtype != np.uint8:
                arr = arr.astype(np.uint8)

            img = Image.fromarray(arr).convert("RGB")
        except Exception as exc:
            raise InvalidImageError(f"Failed to convert numpy array to image: {exc}") from exc

    else:
        raise InvalidImageError(
            f"Unsupported image source type: {type(source).__name__}. "
            "Expected str, Path, bytes, PIL.Image, or numpy.ndarray."
        )

    # Validate image dimensions
    w, h = img.size
    if w < min_dimension or h < min_dimension:
        raise InvalidImageError(
            f"Image dimensions ({w}x{h}) are too small (minimum {min_dimension}x{min_dimension})"
        )

    # Optional resize
    if target_size is not None:
        target_w, target_h = target_size
        if target_w <= 0 or target_h <= 0:
            raise ValueError(f"Target size must be positive, got {target_size}")
        img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)

    return img
