"""DataProvider interface.

Feature code (routing, prediction, ...) depends only on this class, never on
where data comes from. Subclasses implement one method, `fetch`; the typed
convenience methods below are built on top of it.

All records are plain dicts shaped like Person 3's future API responses:
string ids, ISO-8601 UTC timestamps, locations as {"lat": .., "lng": ..}.
Filters: any key other than start/end is an exact-match field filter; None
values are ignored. start/end (ISO-8601 strings) bound the resource's time
field, inclusive.
"""
from abc import ABC, abstractmethod
from typing import Any

from .resources import Resource

Record = dict[str, Any]


class DataProvider(ABC):
    @abstractmethod
    def fetch(self, resource: Resource, **filters: Any) -> list[Record]:
        """Return the records of `resource` matching `filters`."""

    # -- typed convenience methods -------------------------------------
    def get_bins(self, ward_id: str | None = None, bin_id: str | None = None) -> list[Record]:
        return self.fetch(Resource.BINS, ward_id=ward_id, bin_id=bin_id)

    def get_fill_history(
        self, bin_id: str | None = None, start: str | None = None, end: str | None = None
    ) -> list[Record]:
        return self.fetch(Resource.FILL_HISTORY, bin_id=bin_id, start=start, end=end)

    def get_waste_requests(
        self, status: str | None = None, start: str | None = None, end: str | None = None
    ) -> list[Record]:
        return self.fetch(Resource.WASTE_REQUESTS, status=status, start=start, end=end)

    def get_vehicles(self, status: str | None = None) -> list[Record]:
        return self.fetch(Resource.VEHICLES, status=status)

    def get_facilities(self, facility_type: str | None = None) -> list[Record]:
        return self.fetch(Resource.FACILITIES, facility_type=facility_type)

    def get_collection_history(
        self,
        bin_id: str | None = None,
        vehicle_id: str | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> list[Record]:
        return self.fetch(
            Resource.COLLECTION_HISTORY, bin_id=bin_id, vehicle_id=vehicle_id, start=start, end=end
        )

    def get_sla_history(self, start: str | None = None, end: str | None = None) -> list[Record]:
        return self.fetch(Resource.SLA_HISTORY, start=start, end=end)

    def get_dumping_events(self, start: str | None = None, end: str | None = None) -> list[Record]:
        return self.fetch(Resource.DUMPING_EVENTS, start=start, end=end)
