"""Abstract base class for waste classification backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from PIL import Image

from safaisaathi_ai.classification.types import RawInferenceResult


class BaseClassifierBackend(ABC):
    """Abstract interface defining the execution contract for inference backends."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name or identifier of the underlying model."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Returns True if the backend dependencies and weights are available."""
        pass

    @abstractmethod
    def predict(
        self,
        image: Image.Image,
        conf_threshold: float = 0.25,
    ) -> RawInferenceResult:
        """Performs raw inference on a preprocessed PIL image."""
        pass
