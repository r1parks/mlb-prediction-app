"""Contract, validator, writer, and end-to-end 4-phase pipeline tests (Step 6)."""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from pipeline.export.validators import (
    PublishValidationError,
    validate_unrounded_games,
    validate_unrounded_standings,
)
from pipeline.export.writer import (
    build_games_payload,
    build_standings_payload,
    format_revision,
    publish_snapshot,
    read_snapshot_index,
)
from pipeline.ingest.base import DEFAULT_GAME_TYPES, MLBDataProvider
from pipeline.ingest.normalize import Game, games_to_parquet_bytes, normalize_teams
from pipeline.model.elo import BasicEloPredictor
from pipeline.run_daily import main as cli_main
from pipeline.run_daily import run_backfill_season, run_single_date
from pipeline.sim.regular_season import SeasonSimulationResult, TeamSimulationResult, simulate_season
from pipeline.state import derive_standings, partition_games_as_of
from pipeline.storage import (
    CACHE_CONTROL_INDEX,
    CACHE_CONTROL_SNAPSHOT,
    LocalStorage,
    Storage,
    archive_games_key,
    snapshot_games_key,
    snapshot_index_key,
    snapshot_standings_key,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_2024_games_and_teams() -> tuple[list[Game], dict[str, Any]]:
    raw_bytes = gzip.decompress((FIXTURES_DIR / "games_2024.json.gz").read_bytes())
    games = [Game(**row) for row in json.loads(raw_bytes)]
    teams_raw = json.loads((FIXTURES_DIR / "mlb_teams_2024.json").read_text(encoding="utf-8"))
    return games, teams_raw


def _games_to_raw_schedule(games: Sequence[Game]) -> dict[str, Any]:
    """Convert canonical Game objects back into raw MLB /schedule shape for mock API tests."""
    by_date: dict[str, list[dict[str, Any]]] = {}
    status_map = {
        "final": {"abstractGameState": "Final", "codedGameState": "F", "statusCode": "F", "detailedState": "Final"},
        "cancelled": {"abstractGameState": "Final", "codedGameState": "C", "statusCode": "CR", "detailedState": "Cancelled"},
        "postponed": {"abstractGameState": "Final", "codedGameState": "D", "statusCode": "DR", "detailedState": "Postponed"},
        "suspended": {"abstractGameState": "Live", "codedGameState": "T", "statusCode": "TR", "detailedState": "Suspended: Rain"},
        "scheduled": {"abstractGameState": "Preview", "codedGameState": "S", "statusCode": "S", "detailedState": "Scheduled"},
    }
    for g in games:
        bucket = g.completion_date if (g.status == "final" and g.completion_date) else g.date
        st = dict(status_map[g.status])
        st["startTimeTBD"] = g.start_time_tbd
        entry: dict[str, Any] = {
            "gamePk": g.game_pk,
            "gameType": g.game_type,
            "season": str(g.season),
            "officialDate": g.date,
            "gameDate": g.game_datetime,
            "gameNumber": g.game_number,
            "seriesDescription": g.series_description,
            "status": st,
            "teams": {
                "home": {"team": {"id": g.home_team_id}, "score": g.home_runs},
                "away": {"team": {"id": g.away_team_id}, "score": g.away_runs},
            },
            "venue": {"id": g.venue_id} if g.venue_id is not None else {},
            "linescore": {"currentInning": g.innings} if g.innings is not None else {},
        }
        if g.completion_date and g.completion_date > g.date:
            entry["resumedFromDate"] = g.date
        by_date.setdefault(bucket, []).append(entry)

    return {
        "dates": [{"date": d, "games": gs} for d, gs in sorted(by_date.items())],
    }


class _MockSeasonProvider(MLBDataProvider):
    def __init__(self, teams_by_season: dict[int, dict[str, Any]], sched_by_season: dict[int, dict[str, Any]]) -> None:
        self._teams = teams_by_season
        self._sched = sched_by_season

    def fetch_teams(self, season: int) -> dict[str, Any]:
        return self._teams[season]

    def fetch_schedule(
        self,
        season: int,
        game_types: Sequence[str] = DEFAULT_GAME_TYPES,
    ) -> dict[str, Any]:
        return self._sched[season]

    def fetch_standings(self, date: str, season: int | None = None) -> dict[str, Any]:
        return {"records": []}


class _RecordingStorage(Storage):
    """Wraps LocalStorage while recording exact write order and cache headers."""

    def __init__(self, inner: LocalStorage) -> None:
        self._inner = inner
        self.writes: list[tuple[str, str | None, str | None]] = []

    def read_bytes(self, key: str) -> bytes:
        return self._inner.read_bytes(key)

    def write_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str | None = None,
        cache_control: str | None = None,
    ) -> None:
        self.writes.append((key, content_type, cache_control))
        self._inner.write_bytes(key, data, content_type=content_type, cache_control=cache_control)

    def exists(self, key: str) -> bool:
        return self._inner.exists(key)


def test_pre_serialization_validators_catch_all_invariant_violations() -> None:
    games_2024, teams_raw = _load_2024_games_and_teams()
    teams = normalize_teams(teams_raw, season=2024)
    partition = partition_games_as_of(games_2024, "2024-07-01")
    standings = derive_standings(teams, partition)
    elo = BasicEloPredictor()
    elo.fit(partition.completed_regular, prior={"as_of_date": "2024-07-01"})
    sim = simulate_season(standings, partition, elo, "regular_season", n_sims=200, seed=42)
    metrics = elo.get_team_metrics()

    # Valid baseline passes cleanly.
    validate_unrounded_standings(standings, sim, metrics, "regular_season")

    # 1. NaN in model_metrics rejected.
    bad_metrics = {tid: dict(m) for tid, m in metrics.items()}
    bad_metrics[147]["elo"] = float("nan")
    with pytest.raises(PublishValidationError, match="finite"):
        validate_unrounded_standings(standings, sim, bad_metrics, "regular_season")

    # 2. Schedule sum mismatch (proj_wins + proj_losses != total_games) rejected.
    bad_teams = dict(sim.teams)
    bad_teams[147] = dataclasses.replace(bad_teams[147], proj_wins=bad_teams[147].proj_wins + 1.0)
    bad_sim = dataclasses.replace(sim, teams=bad_teams)
    with pytest.raises(PublishValidationError, match="Schedule consistency"):
        validate_unrounded_standings(standings, bad_sim, metrics, "regular_season")

    # 3. WS probability conservation failure rejected.
    bad_ws_teams = dict(sim.teams)
    bad_ws_teams[147] = dataclasses.replace(bad_ws_teams[147], ws_prob=min(1.0, bad_ws_teams[147].ws_prob + 0.05))
    with pytest.raises(PublishValidationError, match="ws_prob sum"):
        validate_unrounded_standings(standings, dataclasses.replace(sim, teams=bad_ws_teams), metrics, "regular_season")

    # 4. Unlocked probabilities in postseason rejected.
    with pytest.raises(PublishValidationError, match="lock to"):
        validate_unrounded_standings(standings, sim, metrics, "postseason")

    # 5. Games validator rejects non-empty games in offseason, out-of-bounds probs, duplicates.
    sample_game = partition.remaining_regular[0]
    valid_ids = {t.team_id for t in teams}
    with pytest.raises(PublishValidationError, match="empty in offseason"):
        validate_unrounded_games([sample_game], {sample_game.game_pk: 0.55}, valid_ids, "offseason")
    with pytest.raises(PublishValidationError, match="0.0 < p < 1.0"):
        validate_unrounded_games([sample_game], {sample_game.game_pk: 1.0}, valid_ids, "regular_season")
    with pytest.raises(PublishValidationError, match="Duplicate game_pk"):
        validate_unrounded_games([sample_game, sample_game], {sample_game.game_pk: 0.55}, valid_ids, "regular_season")


def test_publish_snapshot_enforces_index_last_order_and_revision_bumps(tmp_path: Path) -> None:
    games_2024, teams_raw = _load_2024_games_and_teams()
    teams = normalize_teams(teams_raw, season=2024)
    teams_by_id = {t.team_id: t for t in teams}
    partition = partition_games_as_of(games_2024, "2024-07-01")
    standings = derive_standings(teams, partition)
    elo = BasicEloPredictor()
    elo.fit(partition.completed_regular, prior={"as_of_date": "2024-07-01"})
    sim = simulate_season(standings, partition, elo, "regular_season", n_sims=200, seed=42)

    rec_storage = _RecordingStorage(LocalStorage(tmp_path))
    ts1 = "2024-07-01T09:00:00Z"
    standings_json = build_standings_payload(
        standings, sim, elo.get_team_metrics(), generated_at=ts1, snapshot_origin="live", model_version="elo-v1"
    )
    games_json = build_games_payload(
        [], {}, teams_by_id, as_of_date="2024-07-01", season_phase="regular_season", generated_at=ts1, snapshot_origin="live"
    )

    idx1 = publish_snapshot(rec_storage, standings_json, games_json, generated_at=ts1)
    assert rec_storage.writes == [
        (snapshot_standings_key("2024-07-01"), "application/json", CACHE_CONTROL_SNAPSHOT),
        (snapshot_games_key("2024-07-01"), "application/json", CACHE_CONTROL_SNAPSHOT),
        (snapshot_index_key(), "application/json", CACHE_CONTROL_INDEX),
    ]
    assert idx1["latest_date"] == "2024-07-01"
    assert idx1["latest_revision"] == format_revision(ts1) == "20240701T090000Z"

    # Same-day rerun bumps latest_revision without duplicating date.
    ts2 = "2024-07-01T15:30:00Z"
    standings_json["generated_at"] = ts2
    games_json["generated_at"] = ts2
    idx2 = publish_snapshot(rec_storage, standings_json, games_json, generated_at=ts2)
    assert idx2["dates"] == ["2024-07-01"]
    assert idx2["latest_revision"] == "20240701T153000Z"


def test_end_to_end_mock_api_all_four_phases_auto_archive_and_offseason_noop(tmp_path: Path) -> None:
    games_2024, teams_raw = _load_2024_games_and_teams()
    raw_sched_2024 = _games_to_raw_schedule(games_2024)
    provider = _MockSeasonProvider({2024: teams_raw}, {2024: raw_sched_2024})
    storage = LocalStorage(tmp_path)

    # 1. Preseason (2024-03-10: within 14-day window before Seoul Series 2024-03-20)
    r_pre = run_single_date(
        as_of_date="2024-03-10",
        provider=provider,
        storage=storage,
        n_sims=200,
        generated_at="2024-03-10T09:00:00Z",
    )
    assert r_pre.published and r_pre.season == 2024 and r_pre.season_phase == "preseason"
    st_pre = json.loads(storage.read_bytes(snapshot_standings_key("2024-03-10")))
    assert all(t["wins"] == 0 and t["losses"] == 0 for t in st_pre["teams"])

    # 2. Regular season (2024-07-01)
    r_reg = run_single_date(
        as_of_date="2024-07-01",
        provider=provider,
        storage=storage,
        n_sims=200,
        generated_at="2024-07-01T09:00:00Z",
    )
    assert r_reg.published and r_reg.season_phase == "regular_season"
    assert r_reg.upcoming_games_count > 0

    # 3. Postseason (2024-10-01)
    r_post = run_single_date(
        as_of_date="2024-10-01",
        provider=provider,
        storage=storage,
        n_sims=200,
        generated_at="2024-10-01T09:00:00Z",
    )
    assert r_post.published and r_post.season_phase == "postseason"
    st_post = json.loads(storage.read_bytes(snapshot_standings_key("2024-10-01")))
    assert all(t["div_prob"] in (0.0, 1.0) and t["playoff_prob"] in (0.0, 1.0) for t in st_post["teams"])

    # 4. Offseason first run (2024-10-31): publishes final standings with games=[] AND auto-archives!
    assert not storage.exists(archive_games_key(2024))
    r_off1 = run_single_date(
        as_of_date="2024-10-31",
        provider=provider,
        storage=storage,
        n_sims=200,
        generated_at="2024-10-31T09:00:00Z",
    )
    assert r_off1.published and r_off1.season_phase == "offseason"
    assert r_off1.upcoming_games_count == 0
    assert storage.exists(archive_games_key(2024))
    g_off = json.loads(storage.read_bytes(snapshot_games_key("2024-10-31")))
    assert g_off["games"] == []
    st_off = json.loads(storage.read_bytes(snapshot_standings_key("2024-10-31")))
    lad = next(t for t in st_off["teams"] if t["team_id"] == 119)
    assert lad["ws_prob"] == 1.0

    # 5. Offseason subsequent daily run (2024-12-06): NO-OP guard fires, index.json untouched!
    index_before = read_snapshot_index(storage)
    r_noop = run_single_date(
        as_of_date="2024-12-06",
        provider=provider,
        storage=storage,
        n_sims=200,
        generated_at="2024-12-06T09:00:00Z",
    )
    assert not r_noop.published
    assert r_noop.season_phase == "offseason"
    assert "already published on 2024-10-31" in (r_noop.skipped_reason or "")
    assert read_snapshot_index(storage) == index_before
    assert not storage.exists(snapshot_standings_key("2024-12-06"))


def test_backfill_mode_via_cli_across_regular_season_and_postseason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    games_2024, teams_raw = _load_2024_games_and_teams()
    storage = LocalStorage(tmp_path)
    storage.write_bytes(archive_games_key(2024), games_to_parquet_bytes(games_2024))

    provider = _MockSeasonProvider({2024: teams_raw}, {})
    rc = cli_main(
        [
            "--backfill",
            "--season",
            "2024",
            "--start-date",
            "2024-09-29",
            "--end-date",
            "2024-10-02",
            "--n-sims",
            "200",
            "--storage-dir",
            str(tmp_path),
        ],
        provider=provider,
        storage=storage,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Backfill complete for 2024: 4 snapshots" in out

    idx = read_snapshot_index(storage)
    assert idx is not None
    assert idx["dates"] == ["2024-09-29", "2024-09-30", "2024-10-01", "2024-10-02"]
    assert idx["latest_date"] == "2024-10-02"

    # Sept 30 stays regular_season (Mets-Braves DH); Oct 1 flips cleanly to postseason.
    st_sep30 = json.loads(storage.read_bytes(snapshot_standings_key("2024-09-30")))
    st_oct01 = json.loads(storage.read_bytes(snapshot_standings_key("2024-10-01")))
    assert st_sep30["season_phase"] == "regular_season"
    assert st_sep30["snapshot_origin"] == "backfill"
    assert st_oct01["season_phase"] == "postseason"
    assert st_oct01["snapshot_origin"] == "backfill"
