"""Central registry of named MLB Predictor factories for benchmarking and ensembles."""

from __future__ import annotations

from collections.abc import Callable

from pipeline.model.base import Predictor
from pipeline.model.baselines import HomeFieldBaseline, WinRateLog5Baseline
from pipeline.model.box_srs import BoxscoreSrsPredictor
from pipeline.model.bullpen import BullpenFipPredictor
from pipeline.model.elo import BasicEloPredictor, EloParams
from pipeline.model.mov_elo import MovEloPredictor
from pipeline.model.srs import SrsPredictor
from pipeline.model.starter import StarterPitcherPredictor


def _build_ensemble_v2() -> Predictor:
    from pipeline.model.production import get_production_predictor

    return get_production_predictor()


MODEL_REGISTRY: dict[str, Callable[[], Predictor]] = {
    "baseline-home": HomeFieldBaseline,
    "baseline-log5": WinRateLog5Baseline,
    "elo-v1": BasicEloPredictor,
    "elo-tuned": lambda: BasicEloPredictor(
        EloParams(
            model_version="elo-tuned-v1",
            initial_rating=1500.0,
            k_factor=5.5,
            home_field_advantage=23.0,
            offseason_regression=0.30,
        )
    ),
    "elo-mov": MovEloPredictor,
    "srs": SrsPredictor,
    "box-srs": BoxscoreSrsPredictor,
    "starter-fip": StarterPitcherPredictor,
    "bullpen-fip": BullpenFipPredictor,
    "ensemble-v2": _build_ensemble_v2,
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
