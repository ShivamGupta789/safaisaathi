"""Regenerate the overflow-prediction baseline (deterministic, SYNTHETIC data).

    python scripts/train_overflow_model.py
    python scripts/train_overflow_model.py --seed 7 --output-dir /tmp/overflow_model

The model is written to models_store/trained/overflow_xgb/ (git-ignored).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safaisaathi_ai.prediction.overflow.training import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
