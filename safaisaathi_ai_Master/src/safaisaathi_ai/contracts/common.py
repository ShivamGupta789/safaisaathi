"""Shared building blocks. Imports nothing from sibling contract modules."""
from enum import Enum
from typing import Annotated, Any, Generic, TypeVar

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

# IDs are always non-empty strings (Person 3's DB ids will likely be ObjectId strings).
# Pydantic v2 does not coerce int -> str, so numeric ids are rejected on purpose.
Id = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

Probability = Annotated[float, Field(ge=0, le=1)]
Percent = Annotated[float, Field(ge=0, le=100)]
NonNegative = Annotated[float, Field(ge=0)]
Positive = Annotated[float, Field(gt=0)]


class ContractModel(BaseModel):
    """Base for INPUT records from Person 3: unknown extra fields are ignored."""

    model_config = ConfigDict(extra="ignore")


class OutputModel(BaseModel):
    """Base for OUTPUTS we produce: unknown fields are rejected (catches typos)."""

    model_config = ConfigDict(extra="forbid")


class LatLng(ContractModel):
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)


class Level(str, Enum):
    """Our own low/medium/high vocabulary for risk and priority outputs."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PriorityLevel(str, Enum):
    """Action level for the Dynamic Priority Engine (derived from the 0-100 score)."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class WasteClass(str, Enum):
    """The SafaiSaathi waste classes (see classification architecture)."""

    PLASTIC = "plastic"
    PAPER = "paper"
    GLASS = "glass"
    METAL = "metal"
    ORGANIC = "organic"
    E_WASTE = "e-waste"
    MIXED = "mixed"


T = TypeVar("T")


class DataEnvelope(ContractModel, Generic[T]):
    """API list shape used by the mock files: {"data": [...], "meta": {...}}."""

    data: list[T]
    meta: dict[str, Any] = Field(default_factory=dict)


class ResultEnvelope(OutputModel, Generic[T]):
    """Wrapper for everything this service returns."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    request_id: Id
    model_version: str | None = None
    generated_at: AwareDatetime
    data: T
    warnings: list[str] = Field(default_factory=list)
