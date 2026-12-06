"""Unauthenticated MLB Stats API client with retries and exponential backoff."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from pipeline.ingest.base import DEFAULT_GAME_TYPES, MLBDataProvider

MLB_API_BASE_URL = "https://statsapi.mlb.com/api/v1"
SCHEDULE_HYDRATE = "linescore,probablePitcher,venue"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class MLBStatsAPIClient(MLBDataProvider):
    """HTTP client for https://statsapi.mlb.com/api/v1/."""

    def __init__(
        self,
        *,
        base_url: str = MLB_API_BASE_URL,
        timeout: float = 30.0,
        max_retries: int = 4,
        backoff_base: float = 0.5,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=base_url,
            timeout=timeout,
            headers={"Accept": "application/json", "User-Agent": "mlb-prediction-app/0.1"},
        )
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._sleep = sleep_fn

    def __enter__(self) -> MLBStatsAPIClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying httpx.Client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def _retry_delay(self, attempt: int, response: httpx.Response | None = None) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after is not None:
                try:
                    delay = float(retry_after)
                    if delay >= 0:
                        return delay
                except ValueError:
                    pass
        return self._backoff_base * (2**attempt)

    def _get_json(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.get(path, params=params)
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    raise
                self._sleep(self._retry_delay(attempt))
                continue

            if response.status_code in RETRYABLE_STATUS_CODES:
                if attempt >= self._max_retries:
                    response.raise_for_status()
                self._sleep(self._retry_delay(attempt, response))
                continue

            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object from {path}, got {type(payload).__name__}")
            return payload

        assert last_exc is not None  # pragma: no cover
        raise last_exc  # pragma: no cover

    def fetch_teams(self, season: int) -> dict[str, Any]:
        """Call GET /teams?sportId=1&season={season}."""
        return self._get_json("/teams", params={"sportId": 1, "season": season})

    def fetch_schedule(
        self,
        season: int,
        game_types: Sequence[str] = DEFAULT_GAME_TYPES,
    ) -> dict[str, Any]:
        """Call GET /schedule?sportId=1&season={season}&gameType=...&hydrate=..."""
        game_type_param = ",".join(game_types)
        return self._get_json(
            "/schedule",
            params={
                "sportId": 1,
                "season": season,
                "gameType": game_type_param,
                "hydrate": SCHEDULE_HYDRATE,
            },
        )

    def fetch_standings(self, date: str) -> dict[str, Any]:
        """Call GET /standings?leagueId=103,104&date={date} (validation reference only)."""
        return self._get_json(
            "/standings",
            params={"leagueId": "103,104", "date": date},
        )
