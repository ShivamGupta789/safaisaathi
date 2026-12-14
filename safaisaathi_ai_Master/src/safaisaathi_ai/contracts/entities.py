"""Current-state records: bins, requests, vehicles, facilities.

Field names follow data/mock/*.json. Free-text vocabularies (status, category,
bin_type, ...) are plain strings because Person 3's values are not known yet.
"""
from pydantic import AwareDatetime, model_validator

from .common import ContractModel, Id, LatLng, Positive


class Bin(ContractModel):
    bin_id: Id
    location: LatLng
    ward_id: Id | None = None
    bin_type: str | None = None
    capacity_l: Positive | None = None
    zone_type: str | None = None
    status: str | None = None


class WasteRequest(ContractModel):
    request_id: Id
    location: LatLng
    category: str
    status: str
    created_at: AwareDatetime
    severity: str | None = None
    ward_id: Id | None = None
    source: str | None = None
    resolved_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _resolved_after_created(self):
        if self.resolved_at and self.resolved_at < self.created_at:
            raise ValueError("resolved_at must not be before created_at")
        return self


class Vehicle(ContractModel):
    vehicle_id: Id
    capacity_kg: Positive
    type: str | None = None
    depot_id: Id | None = None
    shift_start: AwareDatetime | None = None
    shift_end: AwareDatetime | None = None
    status: str | None = None
    location: LatLng | None = None

    @model_validator(mode="after")
    def _shift_order(self):
        if self.shift_start and self.shift_end and self.shift_end < self.shift_start:
            raise ValueError("shift_end must not be before shift_start")
        return self


class Facility(ContractModel):
    facility_id: Id
    facility_type: str
    location: LatLng
    name: str | None = None
