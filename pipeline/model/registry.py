"""Central registry of named MLB Predictor factories for benchmarking and ensembles."""

from __future__ import annotations

from collections.abc import Callable

from pipeline.model.base import Predictor
from pipeline.model.baselines import HomeFieldBaseline, WinRateLog5Baseline
from pipeline.model.elo import BasicEloPredictor

MODEL_REGISTRY: dict[str, Callable[[], Predictor]] = {
    "baseline-home": HomeFieldBaseline,
    "baseline-log5": WinRateLog5Baseline,
    "elo-v1": BasicEloPredictor,
}


def list_registered_models() -> list[str]:
    """Return registered model names in deterministic display order."""
    return list(MODEL_REGISTRY.keys())


def get_predictor_factory(name: str) -> Callable[[], Predictor]:
    """Look up a predictor factory by its registered short name."""
    if name not in MODEL_REGISTRY:
        available = ", ".join(list_registered_models())
        raise KeyError(f"Unknown model {name!r}. Registered models: {available}")
    return MODEL_REGISTRY[name]
