"""Unauthenticated MLB Stats API client with bounded retries and exponential backoff."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from pipeline.ingest.base import DEFAULT_GAME_TYPES, MLBDataProvider

MLB_API_BASE_URL = "https://statsapi.mlb.com/api/v1"
SCHEDULE_HYDRATE = "linescore,probablePitcher,venue"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_MAX_RETRY_DELAY = 30.0


class MLBStatsAPIClient(MLBDataProvider):
    """HTTP client for https://statsapi.mlb.com/api/v1/."""

    def __init__(
        self,
        *,
        base_url: str = MLB_API_BASE_URL,
        timeout: float = 30.0,
        max_retries: int = 4,
        backoff_base: float = 0.5,
        max_retry_delay: float = DEFAULT_MAX_RETRY_DELAY,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if backoff_base < 0:
            raise ValueError("backoff_base must be >= 0")
        if max_retry_delay < 0:
            raise ValueError("max_retry_delay must be >= 0")
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=base_url,
            timeout=timeout,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=20),
            headers={"Accept": "application/json", "User-Agent": "mlb-prediction-app/0.1"},
        )
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._max_retry_delay = max_retry_delay
        self._sleep = sleep_fn
        self._now = now_fn or (lambda: datetime.now(timezone.utc))

    def __enter__(self) -> MLBStatsAPIClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying httpx.Client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def _parse_retry_after(self, value: str) -> float | None:
        try:
            delay = float(value)
            return max(0.0, delay)
        except ValueError:
            pass
        try:
            retry_dt = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if retry_dt.tzinfo is None:
            retry_dt = retry_dt.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_dt - self._now()).total_seconds())

    def _retry_delay(self, attempt: int, response: httpx.Response | None = None) -> float:
        delay: float | None = None
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after is not None:
                delay = self._parse_retry_after(retry_after)
        if delay is None:
            delay = self._backoff_base * (2**attempt)
        return min(delay, self._max_retry_delay)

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

            try:
                payload = response.json()
            except (json.JSONDecodeError, ValueError) as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    raise ValueError(f"Invalid JSON payload from {path}") from exc
                self._sleep(self._retry_delay(attempt))
                continue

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

    def fetch_standings(self, date: str, season: int | None = None) -> dict[str, Any]:
        """Call GET /standings?leagueId=103,104&season={season}&date={date} (validation reference only)."""
        resolved_season = season if season is not None else int(date[:4])
        return self._get_json(
            "/standings",
            params={"leagueId": "103,104", "season": resolved_season, "date": date},
        )

    def fetch_boxscore(self, game_pk: int) -> dict[str, Any]:
        """Call GET /game/{game_pk}/boxscore."""
        return self._get_json(f"/game/{int(game_pk)}/boxscore", params={})
