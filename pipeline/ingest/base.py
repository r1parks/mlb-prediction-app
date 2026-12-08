"""Abstract data provider interface for MLB schedule, team, and standings ingestion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

DEFAULT_GAME_TYPES: tuple[str, ...] = ("R", "F", "D", "L", "W")
VALID_GAME_TYPES: frozenset[str] = frozenset(DEFAULT_GAME_TYPES)


class MLBDataProvider(ABC):
    """Abstract provider isolating ingestion from the underlying HTTP/data source."""

    @abstractmethod
    def fetch_teams(self, season: int) -> dict[str, Any]:
        """Fetch raw MLB teams payload for a given season (`sportId=1`)."""

    @abstractmethod
    def fetch_schedule(
        self,
        season: int,
        game_types: Sequence[str] = DEFAULT_GAME_TYPES,
    ) -> dict[str, Any]:
        """Fetch raw hydrated MLB schedule payload for a given season."""

    @abstractmethod
    def fetch_standings(self, date: str, season: int | None = None) -> dict[str, Any]:
        """Fetch raw MLB /standings payload for a date (validation reference only)."""

    def fetch_boxscore(self, game_pk: int) -> dict[str, Any]:
        """Fetch raw MLB /game/{game_pk}/boxscore payload for a completed game."""
        raise NotImplementedError(f"{type(self).__name__} does not implement fetch_boxscore()")
