"""Errors raised by data providers."""


class ProviderError(Exception):
    """Base class for all data provider errors."""


class ResourceNotFoundError(ProviderError):
    """The requested resource (e.g. a mock JSON file) does not exist."""


class InvalidPayloadError(ProviderError):
    """The payload exists but is not a valid API-shaped record list."""


class ProviderNotConfiguredError(ProviderError):
    """The provider is a placeholder or is missing required configuration."""
