"""Waste Image Classification module for SafaiSaathi AI."""
from safaisaathi_ai.classification.backends import (
    BaseClassifierBackend,
    MockClassificationBackend,
    YOLOClassificationBackend,
)
from safaisaathi_ai.classification.classifier import WasteClassifier
from safaisaathi_ai.classification.mapping import ClassMapper
from safaisaathi_ai.classification.preprocess import load_and_preprocess_image
from safaisaathi_ai.classification.types import (
    ClassificationError,
    ImageLoadError,
    ImageSource,
    InferenceError,
    InvalidImageError,
    ModelLoadError,
    RawDetection,
    RawInferenceResult,
)

__all__ = [
    "BaseClassifierBackend",
    "ClassMapper",
    "ClassificationError",
    "ImageLoadError",
    "ImageSource",
    "InferenceError",
    "InvalidImageError",
    "MockClassificationBackend",
    "ModelLoadError",
    "RawDetection",
    "RawInferenceResult",
    "WasteClassifier",
    "YOLOClassificationBackend",
    "load_and_preprocess_image",
]
