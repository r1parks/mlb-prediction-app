"""Unit tests for pipeline.ingest.base and pipeline.ingest.mlb_api."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx
import pytest

from pipeline.ingest.base import MLBDataProvider
from pipeline.ingest.mlb_api import MLBStatsAPIClient, SCHEDULE_HYDRATE


def test_provider_abc_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        MLBDataProvider()  # type: ignore[abstract]


def test_fetch_teams_schedule_and_standings_query_params() -> None:
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if request.url.path.endswith("/teams"):
            return httpx.Response(200, json={"teams": []})
        if request.url.path.endswith("/schedule"):
            return httpx.Response(200, json={"dates": []})
        if request.url.path.endswith("/standings"):
            return httpx.Response(200, json={"records": []})
        return httpx.Response(404)

    http_client = httpx.Client(
        base_url="https://statsapi.mlb.com/api/v1",
        transport=httpx.MockTransport(handler),
    )
    with MLBStatsAPIClient(client=http_client) as api:
        assert api.fetch_teams(2025) == {"teams": []}
        assert api.fetch_schedule(2025) == {"dates": []}
        assert api.fetch_standings("2025-06-15") == {"records": []}

    assert len(seen_requests) == 3
    assert dict(seen_requests[0].url.params) == {"sportId": "1", "season": "2025"}
    assert dict(seen_requests[1].url.params) == {
        "sportId": "1",
        "season": "2025",
        "gameType": "R,F,D,L,W",
        "hydrate": SCHEDULE_HYDRATE,
    }
    assert dict(seen_requests[2].url.params) == {
        "leagueId": "103,104",
        "season": "2025",
        "date": "2025-06-15",
    }


def test_retries_with_exponential_backoff_and_bounded_retry_after() -> None:
    attempts = 0
    sleeps: list[float] = []
    fixed_now = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectTimeout("timeout")
        if attempts == 2:
            return httpx.Response(503, text="Service Unavailable")
        if attempts == 3:
            # Excessive Retry-After must be capped at max_retry_delay.
            return httpx.Response(429, headers={"Retry-After": "3600"}, text="Too Many Requests")
        if attempts == 4:
            # HTTP-date Retry-After 12 seconds after fixed_now.
            return httpx.Response(
                429,
                headers={"Retry-After": "Mon, 15 Jun 2026 12:00:12 GMT"},
                text="Too Many Requests",
            )
        if attempts == 5:
            # Timezone-naive HTTP-date Retry-After (treated as UTC, 7s after fixed_now).
            return httpx.Response(
                429,
                headers={"Retry-After": "Mon, 15 Jun 2026 12:00:07"},
                text="Too Many Requests",
            )
        return httpx.Response(200, json={"dates": []})

    http_client = httpx.Client(
        base_url="https://statsapi.mlb.com/api/v1",
        transport=httpx.MockTransport(handler),
    )
    api = MLBStatsAPIClient(
        client=http_client,
        max_retries=6,
        backoff_base=0.5,
        max_retry_delay=15.0,
        sleep_fn=sleeps.append,
        now_fn=lambda: fixed_now,
    )
    assert api.fetch_schedule(2025) == {"dates": []}
    assert attempts == 6
    assert sleeps == [0.5, 1.0, 15.0, 12.0, 7.0]


def test_retries_on_corrupt_json_200_response() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(200, text="<html>transient proxy error</html>")
        return httpx.Response(200, json={"teams": []})

    http_client = httpx.Client(
        base_url="https://statsapi.mlb.com/api/v1",
        transport=httpx.MockTransport(handler),
    )
    api = MLBStatsAPIClient(
        client=http_client,
        max_retries=2,
        backoff_base=0.25,
        sleep_fn=sleeps.append,
    )
    assert api.fetch_teams(2025) == {"teams": []}
    assert attempts == 2
    assert sleeps == [0.25]


def test_raises_after_exhausting_retries_on_invalid_json() -> None:
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    http_client = httpx.Client(
        base_url="https://statsapi.mlb.com/api/v1",
        transport=httpx.MockTransport(handler),
    )
    api = MLBStatsAPIClient(client=http_client, max_retries=1, backoff_base=0.1, sleep_fn=sleeps.append)
    with pytest.raises(ValueError, match="Invalid JSON payload"):
        api.fetch_teams(2025)
    assert sleeps == [0.1]


def test_does_not_retry_non_retryable_4xx() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(404, text="Not Found")

    http_client = httpx.Client(
        base_url="https://statsapi.mlb.com/api/v1",
        transport=httpx.MockTransport(handler),
    )
    api = MLBStatsAPIClient(client=http_client, max_retries=3, sleep_fn=sleeps.append)
    with pytest.raises(httpx.HTTPStatusError):
        api.fetch_teams(1800)

    assert attempts == 1
    assert sleeps == []


def test_exhausted_retries_raise_error() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(502, text="Bad Gateway")

    http_client = httpx.Client(
        base_url="https://statsapi.mlb.com/api/v1",
        transport=httpx.MockTransport(handler),
    )
    api = MLBStatsAPIClient(
        client=http_client,
        max_retries=2,
        backoff_base=0.25,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(httpx.HTTPStatusError):
        api.fetch_schedule(2025)

    assert attempts == 3
    assert sleeps == [0.25, 0.5]
