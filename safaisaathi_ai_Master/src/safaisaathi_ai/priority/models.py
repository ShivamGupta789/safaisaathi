"""Engine-side inputs and outputs (NOT contracts: they are internal to this service).

Person 3's records are passed in as the existing contract models; extra context the
contracts do not carry (zone for a request, classifier output, hazard flag, model
predictions) is passed alongside them, never added to Person 3-owned entities.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from safaisaathi_ai.contracts import (
    Bin, CollectionRecord, FillReading, OverflowPredictionResult, PriorityLevel,
    PriorityResult, SlaRiskResult, WasteClass, WasteRequest,
)


@dataclass(frozen=True)
class BinPriorityInput:
    bin: Bin
    fill_readings: Sequence[FillReading] = ()
    collections: Sequence[CollectionRecord] = ()
    overflow: OverflowPredictionResult | None = None   # from the (future) overflow model
    waste_class: WasteClass | None = None               # e.g. ClassificationResult.label
    hazard_flag: bool = False                           # e.g. ClassificationResult.hazard_flag


@dataclass(frozen=True)
class RequestPriorityInput:
    request: WasteRequest
    sla_risk: SlaRiskResult | None = None               # from the (future) SLA model
    zone_type: str | None = None                        # WasteRequest has no zone field
    waste_class: WasteClass | None = None
    hazard_flag: bool = False


@dataclass(frozen=True)
class ScoredItem:
    item_id: str
    item_type: str                      # "bin" | "request"
    score: float                        # 0..100, rounded
    priority_level: PriorityLevel
    reasons: list[str]
    available_weight: float             # out of 100
    missing_factors: list[str]
    contributions: dict[str, float]     # factor -> points on the final 0..100 scale
    floor_applied: bool = False

    def to_result(self, rank: int) -> PriorityResult:
        return PriorityResult(
            item_id=self.item_id, item_type=self.item_type, score=self.score, rank=rank,
            reasons=list(self.reasons), priority_level=self.priority_level,
        )


@dataclass(frozen=True)
class UnscoredItem:
    item_id: str
    item_type: str
    reason: str
    missing_factors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RankingResult:
    ranked: list[PriorityResult]
    unscored: list[UnscoredItem]

    @property
    def warnings(self) -> list[str]:
        """Ready for ResultEnvelope.warnings."""
        return [f"{u.item_type} {u.item_id} not scored: {u.reason}" for u in self.unscored]
