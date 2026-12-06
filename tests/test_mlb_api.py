"""Unit tests for pipeline.ingest.base and pipeline.ingest.mlb_api."""

from __future__ import annotations

import httpx
import pytest

from pipeline.ingest.base import MLBDataProvider
from pipeline.ingest.mlb_api import MLBStatsAPIClient, SCHEDULE_HYDRATE


def test_provider_abc_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        MLBDataProvider()  # type: ignore[abstract]


def test_fetch_teams_and_schedule_query_params() -> None:
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if request.url.path.endswith("/teams"):
            return httpx.Response(200, json={"teams": []})
        if request.url.path.endswith("/schedule"):
            return httpx.Response(200, json={"dates": []})
        return httpx.Response(404)

    http_client = httpx.Client(
        base_url="https://statsapi.mlb.com/api/v1",
        transport=httpx.MockTransport(handler),
    )
    with MLBStatsAPIClient(client=http_client) as api:
        assert api.fetch_teams(2025) == {"teams": []}
        assert api.fetch_schedule(2025) == {"dates": []}

    assert len(seen_requests) == 2
    assert dict(seen_requests[0].url.params) == {"sportId": "1", "season": "2025"}
    assert dict(seen_requests[1].url.params) == {
        "sportId": "1",
        "season": "2025",
        "gameType": "R,F,D,L,W",
        "hydrate": SCHEDULE_HYDRATE,
    }


def test_retries_with_exponential_backoff_and_retry_after() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectTimeout("timeout")
        if attempts == 2:
            return httpx.Response(503, text="Service Unavailable")
        if attempts == 3:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, text="Too Many Requests")
        return httpx.Response(200, json={"dates": []})

    http_client = httpx.Client(
        base_url="https://statsapi.mlb.com/api/v1",
        transport=httpx.MockTransport(handler),
    )
    api = MLBStatsAPIClient(
        client=http_client,
        max_retries=4,
        backoff_base=0.5,
        sleep_fn=sleeps.append,
    )
    assert api.fetch_schedule(2025) == {"dates": []}
    assert attempts == 4
    assert sleeps == [0.5, 1.0, 1.5]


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
