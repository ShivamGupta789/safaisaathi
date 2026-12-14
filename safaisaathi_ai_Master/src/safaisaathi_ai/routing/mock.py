"""Build a RoutingRequest from the local mock data (no database, no backend)."""
import json
from datetime import datetime, timezone
from pathlib import Path

from ..contracts import Facility, Vehicle
from ..data_providers import InvalidPayloadError, LocalProvider, ResourceNotFoundError
from .models import RoutingConfig, RoutingDepot, RoutingRequest, RoutingStop

STOPS_FILENAME = "routing_stops.json"
# Fixed on purpose (no clock): matches the date range of the other mock files.
DEFAULT_MOCK_START_TIME = datetime(2025, 1, 1, 6, 0, tzinfo=timezone.utc)


def load_mock_stops(data_dir: str | Path | None = None) -> list[RoutingStop]:
    path = LocalProvider(data_dir).data_dir / STOPS_FILENAME
    if not path.is_file():
        raise ResourceNotFoundError(f"routing stops: file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise InvalidPayloadError(f"routing stops: invalid JSON in {path}: {e}") from e
    records = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise InvalidPayloadError(f"routing stops: expected a list of objects in {path}")
    return [RoutingStop.model_validate(r) for r in records]


def load_mock_routing_request(
    data_dir: str | Path | None = None,
    *,
    start_time: datetime | None = None,
    config: RoutingConfig | None = None,
    depot_id: str | None = None,
) -> RoutingRequest:
    """Vehicles + depot come from vehicles.json / facilities.json, stops from routing_stops.json."""
    provider = LocalProvider(data_dir)
    vehicles = [Vehicle.model_validate(r) for r in provider.get_vehicles()]
    depots = [Facility.model_validate(r) for r in provider.get_facilities(facility_type="depot")]
    if depot_id is not None:
        depots = [d for d in depots if d.facility_id == depot_id]
    if not depots:
        raise InvalidPayloadError("no depot facility found in the mock data")
    return RoutingRequest(
        depot=RoutingDepot.from_facility(depots[0]),
        vehicles=vehicles,
        stops=load_mock_stops(provider.data_dir),
        start_time=start_time or DEFAULT_MOCK_START_TIME,
        config=config or RoutingConfig(),
    )
