"""HttpProvider: PLACEHOLDER for Person 3's future MERN/Express API.

It makes no network calls. It only records configuration and defines where
each resource will live (see resources.py). The real implementation will be
added after Person 3 publishes the API contract.
"""
from typing import Any

from .base import DataProvider, Record
from .exceptions import ProviderNotConfiguredError
from .resources import Resource


class HttpProvider(DataProvider):
    def __init__(self, base_url: str | None = None, api_key: str | None = None, timeout_s: float = 10.0):
        self.base_url = base_url.rstrip("/") if base_url else None
        self.api_key = api_key
        self.timeout_s = timeout_s

    def url_for(self, resource: Resource) -> str:
        """Full URL a resource will be fetched from (no request is made)."""
        if not self.base_url:
            raise ProviderNotConfiguredError("HttpProvider: base_url is not set")
        return f"{self.base_url}{resource.spec.http_path}"

    def fetch(self, resource: Resource, **filters: Any) -> list[Record]:
        raise ProviderNotConfiguredError(
            "HttpProvider is a placeholder: Person 3's API is not connected yet. "
            "Use LocalProvider until integration."
        )
