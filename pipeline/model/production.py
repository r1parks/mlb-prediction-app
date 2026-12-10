"""Production predictor factory loading the versioned ensemble-v2 configuration."""

from __future__ import annotations

from pathlib import Path

from pipeline.model.ensemble import EnsembleConfig, EnsemblePredictor

PRODUCTION_CONFIG_PATH = Path(__file__).resolve().parent / "ensemble_v2.json"


def load_production_config(path: Path | None = None) -> EnsembleConfig:
    """Load the frozen production EnsembleConfig from JSON."""
    cfg_path = path if path is not None else PRODUCTION_CONFIG_PATH
    return EnsembleConfig.load_json(cfg_path)


def get_production_predictor(path: Path | None = None) -> EnsemblePredictor:
    """Instantiate the default production predictor (`ensemble-v2`)."""
    return EnsemblePredictor.from_config(load_production_config(path))
