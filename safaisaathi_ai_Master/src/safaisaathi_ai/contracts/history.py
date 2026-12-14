"""Time-stamped historical records (training / feature inputs)."""
from pydantic import AwareDatetime, model_validator

from .common import ContractModel, Id, LatLng, NonNegative, Percent, Positive


class FillReading(ContractModel):
    bin_id: Id
    timestamp: AwareDatetime
    fill_pct: Percent


class CollectionRecord(ContractModel):
    bin_id: Id
    collected_at: AwareDatetime
    kg_collected: NonNegative
    collection_id: Id | None = None
    vehicle_id: Id | None = None


class SlaRecord(ContractModel):
    request_id: Id
    category: str
    created_at: AwareDatetime
    sla_hours: Positive
    severity: str | None = None
    resolved_at: AwareDatetime | None = None
    breached: bool | None = None

    @model_validator(mode="after")
    def _resolved_after_created(self):
        if self.resolved_at and self.resolved_at < self.created_at:
            raise ValueError("resolved_at must not be before created_at")
        return self


class DumpingEvent(ContractModel):
    event_id: Id
    location: LatLng
    timestamp: AwareDatetime
    waste_type: str | None = None
    volume_est: str | None = None
    verified: bool | None = None
