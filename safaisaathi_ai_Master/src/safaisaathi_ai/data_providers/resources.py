"""Catalogue of resources a provider can serve.

Each resource knows:
- its mock file name (LocalProvider),
- its future REST path on Person 3's API (HttpProvider; placeholder values),
- which field holds its timestamp, used for start/end filtering.
"""
from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class ResourceSpec:
    filename: str
    http_path: str
    time_field: str | None = None


class Resource(Enum):
    BINS = ResourceSpec("bins.json", "/api/bins")
    FILL_HISTORY = ResourceSpec("fill_history.json", "/api/bins/fill-history", "timestamp")
    WASTE_REQUESTS = ResourceSpec("waste_requests.json", "/api/requests", "created_at")
    VEHICLES = ResourceSpec("vehicles.json", "/api/vehicles")
    FACILITIES = ResourceSpec("facilities.json", "/api/facilities")
    COLLECTION_HISTORY = ResourceSpec("collection_history.json", "/api/collections", "collected_at")
    SLA_HISTORY = ResourceSpec("sla_history.json", "/api/sla-history", "created_at")
    DUMPING_EVENTS = ResourceSpec("dumping_events.json", "/api/dumping-events", "timestamp")

    @property
    def spec(self) -> ResourceSpec:
        return self.value
