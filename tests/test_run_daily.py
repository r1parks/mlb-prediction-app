"""Unit tests for pipeline.run_daily CLI entrypoint."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from pipeline.ingest.base import DEFAULT_GAME_TYPES, MLBDataProvider
from pipeline.ingest.normalize import load_archived_season
from pipeline.run_daily import main
from pipeline.storage import LocalStorage, archive_games_key

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


class _FakeProvider(MLBDataProvider):
    def __init__(self) -> None:
        self.teams_calls: list[int] = []
        self.schedule_calls: list[int] = []
        self._teams = json.loads((FIXTURES_DIR / "mlb_teams_2024.json").read_text(encoding="utf-8"))
        self._schedule = json.loads(
            (FIXTURES_DIR / "mlb_schedule_anomalies_2024.json").read_text(encoding="utf-8")
        )

    def fetch_teams(self, season: int) -> dict[str, Any]:
        self.teams_calls.append(season)
        return self._teams

    def fetch_schedule(
        self,
        season: int,
        game_types: Sequence[str] = DEFAULT_GAME_TYPES,
    ) -> dict[str, Any]:
        self.schedule_calls.append(season)
        return self._schedule

    def fetch_standings(self, date: str, season: int | None = None) -> dict[str, Any]:
        return {"records": []}


def test_run_daily_archive_season_cli_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    provider = _FakeProvider()
    storage = LocalStorage(tmp_path)

    # An 8-game partial fixture is rejected unless --force is passed.
    with pytest.raises(ValueError, match="not yet complete"):
        main(
            ["--archive-season", "2024", "--storage-dir", str(tmp_path)],
            provider=provider,
            storage=storage,
        )
    assert not storage.exists(archive_games_key(2024))

    # Passing --force explicitly allows archiving an in-progress/partial season.
    exit_code = main(
        ["--archive-season", "2024", "--force", "--storage-dir", str(tmp_path)],
        provider=provider,
        storage=storage,
    )

    assert exit_code == 0
    assert provider.teams_calls == [2024, 2024]
    assert provider.schedule_calls == [2024, 2024]
    assert storage.exists(archive_games_key(2024))

    loaded = load_archived_season(2024, storage)
    assert len(loaded) == 8

    stdout = capsys.readouterr().out
    assert "Archived 2024" in stdout
    assert "8 games" in stdout


def test_run_daily_backfill_requires_season_flag() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--backfill"])
    assert exc_info.value.code == 2
