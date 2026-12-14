"""Internal data structures, type aliases, and exceptions for classification."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence, Union

from PIL import Image

try:
    import numpy as np
    NpArrayType = np.ndarray
except ImportError:  # pragma: no cover
    NpArrayType = Any

ImageSource = Union[str, Path, bytes, Image.Image, NpArrayType]


# Custom Exceptions
class ClassificationError(Exception):
    """Base exception for all classification operations."""
    pass


class ImageLoadError(ClassificationError):
    """Raised when an image cannot be located or opened."""
    pass


class InvalidImageError(ClassificationError):
    """Raised when image content is corrupted, empty, or unreadable."""
    pass


class ModelLoadError(ClassificationError):
    """Raised when a model or backend cannot be initialized."""
    pass


class InferenceError(ClassificationError):
    """Raised when model inference fails during runtime."""
    pass


@dataclass(frozen=True)
class RawDetection:
    """Detection output from an inference backend before canonical mapping."""
    raw_label: str
    confidence: float
    bbox: tuple[float, float, float, float] | None = None  # (x_min, y_min, x_max, y_max)


@dataclass(frozen=True)
class RawInferenceResult:
    """Aggregated backend inference result."""
    detections: list[RawDetection] = field(default_factory=list)
    model_name: str = "unknown"
    inference_time_ms: float | None = None
