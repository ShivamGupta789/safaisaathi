"""Inference backends for waste classification."""
from safaisaathi_ai.classification.backends.base import BaseClassifierBackend
from safaisaathi_ai.classification.backends.mock_backend import MockClassificationBackend
from safaisaathi_ai.classification.backends.yolo_backend import YOLOClassificationBackend

__all__ = [
    "BaseClassifierBackend",
    "MockClassificationBackend",
    "YOLOClassificationBackend",
]
