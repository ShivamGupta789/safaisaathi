"""LocalProvider: reads API-shaped JSON files from a directory (default data/mock/).

Accepted file shapes:
    {"data": [ {...}, ... ], "meta": {...}}     (API envelope, preferred)
    [ {...}, ... ]                              (bare list)
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .base import DataProvider, Record
from .exceptions import InvalidPayloadError, ResourceNotFoundError
from .resources import Resource

# src/safaisaathi_ai/data_providers/local_provider.py -> project root is parents[3]
DEFAULT_MOCK_DIR = Path(__file__).resolve().parents[3] / "data" / "mock"


def _parse_ts(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


class LocalProvider(DataProvider):
    def __init__(self, data_dir: str | Path | None = None):
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_MOCK_DIR

    def fetch(self, resource: Resource, **filters: Any) -> list[Record]:
        records = self._load(resource)
        start = filters.pop("start", None)
        end = filters.pop("end", None)
        field_filters = {k: v for k, v in filters.items() if v is not None}

        out = [r for r in records if all(r.get(k) == v for k, v in field_filters.items())]

        time_field = resource.spec.time_field
        if (start or end) and time_field:
            lo = _parse_ts(start) if start else None
            hi = _parse_ts(end) if end else None
            out = [
                r for r in out
                if time_field in r
                and (lo is None or _parse_ts(r[time_field]) >= lo)
                and (hi is None or _parse_ts(r[time_field]) <= hi)
            ]
        return out

    def _load(self, resource: Resource) -> list[Record]:
        path = self.data_dir / resource.spec.filename
        if not path.is_file():
            raise ResourceNotFoundError(f"{resource.name}: file not found: {path}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise InvalidPayloadError(f"{resource.name}: invalid JSON in {path}: {e}") from e

        records = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
            raise InvalidPayloadError(f"{resource.name}: expected a list of objects in {path}")
        return records
