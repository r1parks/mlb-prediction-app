"""Pluggable model-agnostic Predictor interfaces.

Upgrading from Basic Elo (v1) to SRS, margin-of-victory models, pitcher
adjustments, or Bayesian models requires implementing only `Predictor` —
with zero changes to ingestion, simulation, storage, or the frontend.
Models that support fast day-by-day incremental updates can additionally
implement `IncrementalPredictor`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from pipeline.ingest.normalize import Game


class Predictor(ABC):
    """Abstract prediction engine contract (Section 4 of Technical Design Doc)."""

    model_version: str

    @abstractmethod
    def fit(
        self,
        games: Sequence[Game],
        prior: dict[str, Any] | None = None,
    ) -> None:
        """Train or update the model from completed games and optional prior state."""

    @abstractmethod
    def predict_game(
        self,
        home_id: int,
        away_id: int,
        ctx: dict[str, Any] | None = None,
    ) -> float:
        """Return predicted home-team win probability strictly within (0.0, 1.0)."""

    @abstractmethod
    def get_team_metrics(self) -> dict[int, dict[str, float]]:
        """Return arbitrary per-team numeric diagnostics (e.g., {147: {'elo': 1568.2}})."""


class IncrementalPredictor(Predictor):
    """Optional Predictor extension supporting idempotent incremental daily updates."""

    @abstractmethod
    def partial_fit(
        self,
        games: Sequence[Game],
        *,
        target_season: int | None = None,
        as_of_date: str | None = None,
    ) -> None:
        """Incrementally update state from newly completed games without double-counting."""
