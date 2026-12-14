import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODULES = [
    "assets", "classification", "classification.backends",
    "prediction", "prediction.overflow", "prediction.forecasting", "prediction.sla",
    "priority", "routing", "anomaly", "simulation",
    "copilot", "recommendations", "data_providers",
]

DIRS = [
    "configs", "contracts", "data", "models_store", "reports",
    "scripts", "src/safaisaathi_ai", "tests", "docs",
]


def test_package_imports():
    pkg = importlib.import_module("safaisaathi_ai")
    assert pkg.__version__
    for m in MODULES:
        importlib.import_module(f"safaisaathi_ai.{m}")


def test_top_level_dirs_exist():
    for d in DIRS:
        assert (ROOT / d).is_dir(), d
