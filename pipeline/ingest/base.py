"""Abstract data provider interface for MLB schedule and team ingestion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

DEFAULT_GAME_TYPES: tuple[str, ...] = ("R", "F", "D", "L", "W")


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
