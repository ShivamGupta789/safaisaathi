"""HTTP API (FastAPI) exposing the SafaiSaathi AI engines under /ml/*."""
from .app import app, create_app

__all__ = ["app", "create_app"]
