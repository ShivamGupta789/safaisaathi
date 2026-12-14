"""Routing and Dynamic Re-routing models for SafaiSaathi.

Combines:
1. Static Route Optimization input models (RoutingDepot, RoutingStop, RoutingConfig, RoutingRequest)
2. Dynamic Re-routing models (RerouteTriggerType, RerouteTrigger, StopCandidate, RerouteInput)
3. Re-exports of Route contracts (Route, RouteStop, DynamicRerouteResult, SkippedStopInfo)
"""
from __future__ import annotations

from enum import Enum
import math
from typing import Annotated, Any

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from safaisaathi_ai.contracts.common import (
    ContractModel,
    Id,
    LatLng,
    NonNegative,
    Percent,
    PriorityLevel,
    WasteClass,
)
from safaisaathi_ai.contracts.entities import Bin, Facility, Vehicle, WasteRequest
from safaisaathi_ai.contracts.outputs import (
    DynamicRerouteResult,
    Route,
    RouteStop,
    SkippedStopInfo,
)

# Finite, non-negative, bounded: keeps integer scaling inside OR-Tools' int64 range.
MAX_KG = 1_000_000.0
Kg = Annotated[float, Field(ge=0, le=MAX_KG, allow_inf_nan=False)]
Minutes = Annotated[float, Field(ge=0, le=24 * 60, allow_inf_nan=False)]


class _RoutingInput(BaseModel):
    """Routing inputs are built by our own code: unknown fields are rejected (typo guard)."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class RoutingDepot(_RoutingInput):
    depot_id: Id
    location: LatLng

    @classmethod
    def from_facility(cls, facility: Facility) -> "RoutingDepot":
        return cls(depot_id=facility.facility_id, location=facility.location)


class RoutingStop(_RoutingInput):
    """One collection stop. `demand_kg` is the waste to be picked up there."""

    stop_id: Id
    location: LatLng
    demand_kg: Kg
    service_time_min: Minutes | None = None  # None -> RoutingConfig.default_service_time_min

    @classmethod
    def from_bin(cls, bin_: Bin, demand_kg: float, service_time_min: float | None = None):
        return cls(stop_id=bin_.bin_id, location=bin_.location,
                   demand_kg=demand_kg, service_time_min=service_time_min)

    @classmethod
    def from_request(cls, request: WasteRequest, demand_kg: float,
                     service_time_min: float | None = None):
        return cls(stop_id=request.request_id, location=request.location,
                   demand_kg=demand_kg, service_time_min=service_time_min)


class RoutingConfig(_RoutingInput):
    average_speed_kmh: float = Field(default=25.0, gt=0, le=200, allow_inf_nan=False)
    # Haversine is a straight line; road_factor (>= 1) scales it towards road distance.
    road_factor: float = Field(default=1.3, ge=1.0, le=3.0, allow_inf_nan=False)
    default_service_time_min: Minutes = 0.0
    # Optional hard cap on one vehicle's route (travel + service, incl. return to depot).
    max_route_duration_min: float | None = Field(default=None, gt=0, le=7 * 24 * 60,
                                                 allow_inf_nan=False)
    # Safety net only. The default search ends on its own, so this is not normally hit.
    solver_time_limit_s: int = Field(default=10, ge=1, le=600)


class RoutingRequest(_RoutingInput):
    """Everything the optimizer needs. No clock is read anywhere: `start_time` is explicit."""

    depot: RoutingDepot
    vehicles: list[Vehicle] = Field(min_length=1)
    stops: list[RoutingStop] = Field(default_factory=list)
    start_time: AwareDatetime  # all vehicles leave the depot at this time
    config: RoutingConfig = Field(default_factory=RoutingConfig)

    @model_validator(mode="after")
    def _consistent(self):
        vids = [v.vehicle_id for v in self.vehicles]
        if len(set(vids)) != len(vids):
            raise ValueError("vehicle_id values must be unique")
        sids = [s.stop_id for s in self.stops]
        if len(set(sids)) != len(sids):
            raise ValueError("stop_id values must be unique")
        if self.depot.depot_id in sids:
            raise ValueError("a stop_id must not equal the depot_id")
        for v in self.vehicles:
            if not math.isfinite(v.capacity_kg) or v.capacity_kg > MAX_KG:
                raise ValueError(
                    f"vehicle {v.vehicle_id}: capacity_kg must be finite and <= {MAX_KG:g}")
        return self


# ---- Dynamic Re-routing models ----------------------------------------------

class RerouteTriggerType(str, Enum):
    """Explicit triggers supported for Dynamic Re-routing."""

    ROAD_BLOCKED = "ROAD_BLOCKED"
    VEHICLE_UNAVAILABLE = "VEHICLE_UNAVAILABLE"
    CAPACITY_CHANGED = "CAPACITY_CHANGED"
    NEW_HIGH_PRIORITY_REQUEST = "NEW_HIGH_PRIORITY_REQUEST"
    STOP_UNAVAILABLE = "STOP_UNAVAILABLE"
    BIN_CRITICAL = "BIN_CRITICAL"
    VEHICLE_DEVIATION = "VEHICLE_DEVIATION"


class RerouteTrigger(ContractModel):
    """Information about a detected or injected re-routing condition."""

    trigger_type: RerouteTriggerType
    reason: str
    as_of: AwareDatetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class StopCandidate(ContractModel):
    """A collection point candidate (bin or urgent request) to be routed."""

    stop_id: Id
    location: LatLng
    demand_kg: NonNegative = 0.0
    priority_score: Percent | None = None
    priority_level: PriorityLevel | None = None
    waste_type: WasteClass | None = None
    bin_type: str | None = None
    zone_type: str | None = None
    fill_pct: Percent | None = None


class RerouteInput(ContractModel):
    """Input payload for dynamic rerouting."""

    current_route: Route
    vehicle: Vehicle
    completed_stops: list[RouteStop] = Field(default_factory=list)
    remaining_stops: list[RouteStop] = Field(default_factory=list)
    current_vehicle_location: LatLng | None = None
    stop_demands: dict[str, float] = Field(default_factory=dict)
    stop_priorities: dict[str, float] = Field(default_factory=dict)
    stop_locations: dict[str, LatLng] = Field(default_factory=dict)
    vehicle_remaining_capacity: float | None = None
    blocked_edges: list[tuple[str, str]] = Field(default_factory=list)
    unavailable_stops: list[str] = Field(default_factory=list)
    new_urgent_stops: list[StopCandidate] = Field(default_factory=list)
    available_vehicles: list[Vehicle] = Field(default_factory=list)
    depot_location: LatLng | None = None
    depot_id: Id = "depot"
    triggers: list[RerouteTrigger] = Field(default_factory=list)
    deviation_threshold_meters: float = 500.0
    as_of: AwareDatetime | None = None


__all__ = [
    "DynamicRerouteResult",
    "Kg",
    "MAX_KG",
    "Minutes",
    "RerouteInput",
    "RerouteTrigger",
    "RerouteTriggerType",
    "Route",
    "RouteStop",
    "RoutingConfig",
    "RoutingDepot",
    "RoutingRequest",
    "RoutingStop",
    "SkippedStopInfo",
    "StopCandidate",
]
