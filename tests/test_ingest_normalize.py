"""Unit tests for schedule/team normalization, anomaly handling, and Parquet archives."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from pipeline.ingest.base import DEFAULT_GAME_TYPES, MLBDataProvider
from pipeline.ingest.normalize import (
    GAMES_PARQUET_SCHEMA,
    archive_season,
    filter_resolved_games,
    load_archived_season,
    normalize_game_status,
    normalize_schedule,
    normalize_teams,
)
from pipeline.storage import LocalStorage, archive_games_key

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_json(filename: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / filename).read_text(encoding="utf-8"))


class _StaticFixtureProvider(MLBDataProvider):
    def __init__(self, teams_payload: dict[str, Any], schedule_payload: dict[str, Any]) -> None:
        self._teams = teams_payload
        self._schedule = schedule_payload

    def fetch_teams(self, season: int) -> dict[str, Any]:
        return self._teams

    def fetch_schedule(
        self,
        season: int,
        game_types: Sequence[str] = DEFAULT_GAME_TYPES,
    ) -> dict[str, Any]:
        return self._schedule


def test_normalize_teams_captures_franchise_abbreviation_change_oak_to_ath() -> None:
    teams_2024 = normalize_teams(_load_json("mlb_teams_2024.json"), season=2024)
    teams_2025 = normalize_teams(_load_json("mlb_teams_2025.json"), season=2025)

    assert len(teams_2024) == 30
    assert len(teams_2025) == 30

    by_id_2024 = {t.team_id: t for t in teams_2024}
    by_id_2025 = {t.team_id: t for t in teams_2025}

    assert by_id_2024[133].abbr == "OAK"
    assert by_id_2024[133].name == "Oakland Athletics"
    assert by_id_2024[133].league == "AL"
    assert by_id_2024[133].division == "AL West"

    assert by_id_2025[133].abbr == "ATH"
    assert by_id_2025[133].name == "Athletics"
    assert by_id_2025[133].league == "AL"
    assert by_id_2025[133].division == "AL West"

    # All 6 MLB divisions have 5 teams each.
    divisions_2025 = {t.division for t in teams_2025}
    assert divisions_2025 == {
        "AL East",
        "AL Central",
        "AL West",
        "NL East",
        "NL Central",
        "NL West",
    }


def test_normalize_real_2024_schedule_anomalies() -> None:
    teams_2024 = normalize_teams(_load_json("mlb_teams_2024.json"), season=2024)
    valid_ids = {t.team_id for t in teams_2024}
    raw_schedule = _load_json("mlb_schedule_anomalies_2024.json")

    games = normalize_schedule(raw_schedule, season=2024, valid_team_ids=valid_ids)
    # 14 raw schedule entries collapse strictly to 8 unique game_pks.
    assert len(games) == 8
    by_pk = {g.game_pk: g for g in games}
    assert len(by_pk) == 8

    # 1. Double-postponed Mets @ Braves (Apr 10 -> Sep 26 -> Sep 30 DH G1) deduplicated to 1 Final.
    mb_g1 = by_pk[747139]
    assert mb_g1.status == "final"
    assert mb_g1.date == "2024-09-30"
    assert mb_g1.completion_date == "2024-09-30"
    assert mb_g1.game_number == 1
    assert mb_g1.start_time_tbd is False
    assert mb_g1.home_team_id == 144 and mb_g1.away_team_id == 121
    assert mb_g1.home_runs == 7 and mb_g1.away_runs == 8
    assert mb_g1.home_hits == 12 and mb_g1.away_hits == 11
    assert mb_g1.home_errors == 0 and mb_g1.away_errors == 0
    assert mb_g1.innings == 9
    assert mb_g1.venue_id == 4705
    assert mb_g1.home_starter_id == 680885 and mb_g1.away_starter_id == 656731

    # Companion Sept 30 DH Game 2 keyed separately by game_pk with start_time_tbd=True.
    mb_g2 = by_pk[747064]
    assert mb_g2.status == "final"
    assert mb_g2.date == "2024-09-30"
    assert mb_g2.game_number == 2
    assert mb_g2.start_time_tbd is True
    assert mb_g2.home_runs == 3 and mb_g2.away_runs == 0

    # 2. Traditional doubleheader (Tigers @ Mets Apr 4) with startTimeTBD on G2.
    dh_g1 = by_pk[745844]
    dh_g2 = by_pk[745843]
    assert dh_g1.date == dh_g2.date == "2024-04-04"
    assert dh_g1.home_team_id == dh_g2.home_team_id == 121
    assert dh_g1.away_team_id == dh_g2.away_team_id == 116
    assert dh_g1.game_number == 1 and dh_g1.start_time_tbd is False
    assert dh_g2.game_number == 2 and dh_g2.start_time_tbd is True
    assert dh_g1.innings == 11 and dh_g2.innings == 9

    # 3. Suspended game resumed 2 months later (Blue Jays @ Red Sox: Jun 26 -> Aug 26).
    susp = by_pk[746942]
    assert susp.status == "final"
    assert susp.date == "2024-06-26"
    assert susp.completion_date == "2024-08-26"
    assert susp.home_team_id == 111 and susp.away_team_id == 141
    assert susp.home_runs == 1 and susp.away_runs == 4

    # 4. Completed Early rain-shortened official game (8 innings, 9-0).
    early = by_pk[746817]
    assert early.status == "final"
    assert early.date == "2024-04-01"
    assert early.completion_date == "2024-04-01"
    assert early.innings == 8
    assert early.home_runs == 0 and early.away_runs == 9

    # 5. Cancelled late-September rainout (161-game season for Astros & Guardians).
    cancelled = by_pk[746577]
    assert cancelled.status == "cancelled"
    assert cancelled.date == "2024-09-29"
    assert cancelled.completion_date is None
    assert cancelled.home_runs is None and cancelled.away_runs is None
    assert cancelled.innings is None

    # 6. Postseason World Series Game 1.
    ws = by_pk[775300]
    assert ws.game_type == "W"
    assert ws.series_description == "World Series"
    assert ws.status == "final"
    assert ws.completion_date == "2024-10-25"
    assert ws.innings == 10
    assert ws.home_runs == 6 and ws.away_runs == 3


def test_postponed_game_awaiting_makeup_date_is_retained() -> None:
    raw = {
        "dates": [
            {
                "date": "2027-05-03",
                "games": [
                    {
                        "gamePk": 900001,
                        "gameType": "R",
                        "season": "2027",
                        "officialDate": "2027-05-03",
                        "gameDate": "2027-05-03T23:05:00Z",
                        "gameNumber": 1,
                        "seriesDescription": "Regular Season",
                        "status": {
                            "abstractGameState": "Final",
                            "codedGameState": "D",
                            "detailedState": "Postponed",
                            "statusCode": "DR",
                            "startTimeTBD": False,
                            "reason": "Rain",
                        },
                        "teams": {
                            "home": {"team": {"id": 147, "name": "New York Yankees"}},
                            "away": {"team": {"id": 110, "name": "Baltimore Orioles"}},
                        },
                        "venue": {"id": 3313},
                    }
                ],
            }
        ]
    }

    games = normalize_schedule(raw, season=2027, valid_team_ids={147, 110})
    assert len(games) == 1
    assert games[0].game_pk == 900001
    assert games[0].status == "postponed"
    assert games[0].completion_date is None


def test_postponed_game_with_distinct_game_pk_makeup_is_deduplicated() -> None:
    raw = {
        "dates": [
            {
                "date": "2027-05-03",
                "games": [
                    {
                        "gamePk": 900010,
                        "gameType": "R",
                        "season": "2027",
                        "officialDate": "2027-05-03",
                        "gameDate": "2027-05-03T23:05:00Z",
                        "rescheduleGameDate": "2027-07-10",
                        "gameNumber": 1,
                        "status": {
                            "abstractGameState": "Final",
                            "codedGameState": "D",
                            "detailedState": "Postponed",
                            "statusCode": "DR",
                            "startTimeTBD": False,
                        },
                        "teams": {
                            "home": {"team": {"id": 147}},
                            "away": {"team": {"id": 110}},
                        },
                    }
                ],
            },
            {
                "date": "2027-07-10",
                "games": [
                    {
                        "gamePk": 900099,
                        "gameType": "R",
                        "season": "2027",
                        "officialDate": "2027-07-10",
                        "gameDate": "2027-07-10T17:05:00Z",
                        "rescheduledFromDate": "2027-05-03",
                        "gameNumber": 2,
                        "status": {
                            "abstractGameState": "Preview",
                            "codedGameState": "S",
                            "detailedState": "Scheduled",
                            "statusCode": "S",
                            "startTimeTBD": True,
                        },
                        "teams": {
                            "home": {"team": {"id": 147}},
                            "away": {"team": {"id": 110}},
                        },
                    }
                ],
            },
        ]
    }

    games = normalize_schedule(raw, season=2027, valid_team_ids={147, 110})
    assert [g.game_pk for g in games] == [900099]
    assert games[0].status == "scheduled"
    assert games[0].start_time_tbd is True


def test_suspended_in_progress_game_remains_non_final_until_completed() -> None:
    raw = {
        "dates": [
            {
                "date": "2027-06-26",
                "games": [
                    {
                        "gamePk": 900020,
                        "gameType": "R",
                        "season": "2027",
                        "officialDate": "2027-06-26",
                        "gameDate": "2027-06-26T23:10:00Z",
                        "resumeGameDate": "2027-08-26",
                        "gameNumber": 1,
                        "status": {
                            "abstractGameState": "Live",
                            "codedGameState": "T",
                            "detailedState": "Suspended: Rain",
                            "statusCode": "TR",
                            "startTimeTBD": False,
                        },
                        "teams": {
                            "home": {"team": {"id": 111}, "score": 1},
                            "away": {"team": {"id": 141}, "score": 2},
                        },
                    }
                ],
            },
            {
                "date": "2027-08-26",
                "games": [
                    {
                        "gamePk": 900020,
                        "gameType": "R",
                        "season": "2027",
                        "officialDate": "2027-06-26",
                        "gameDate": "2027-08-26T18:05:00Z",
                        "resumedFromDate": "2027-06-26",
                        "gameNumber": 1,
                        "status": {
                            "abstractGameState": "Preview",
                            "codedGameState": "S",
                            "detailedState": "Scheduled",
                            "statusCode": "S",
                            "startTimeTBD": False,
                        },
                        "teams": {
                            "home": {"team": {"id": 111}, "score": 1},
                            "away": {"team": {"id": 141}, "score": 2},
                        },
                    }
                ],
            },
        ]
    }

    games = normalize_schedule(raw, season=2027, valid_team_ids={111, 141})
    assert len(games) == 1
    assert games[0].status == "suspended"
    assert games[0].date == "2027-06-26"
    assert games[0].completion_date is None
    assert games[0].game_datetime == "2027-08-26T18:05:00Z"


def test_filter_resolved_games_excludes_tbd_playoff_matchups() -> None:
    valid_ids = {147, 119}
    raw = {
        "dates": [
            {
                "date": "2027-10-12",
                "games": [
                    {
                        "gamePk": 910001,
                        "gameType": "L",
                        "season": "2027",
                        "officialDate": "2027-10-12",
                        "gameDate": "2027-10-12T23:08:00Z",
                        "gameNumber": 1,
                        "seriesDescription": "ALCS",
                        "status": {
                            "abstractGameState": "Preview",
                            "codedGameState": "S",
                            "detailedState": "Scheduled",
                            "statusCode": "S",
                            "startTimeTBD": True,
                        },
                        "teams": {
                            "home": {"team": {"id": 147, "name": "New York Yankees"}},
                            "away": {"team": {"id": 9999, "name": "ALDS Winner"}},
                        },
                    },
                    {
                        "gamePk": 910002,
                        "gameType": "W",
                        "season": "2027",
                        "officialDate": "2027-10-25",
                        "gameDate": "2027-10-26T00:08:00Z",
                        "gameNumber": 1,
                        "seriesDescription": "World Series",
                        "status": {
                            "abstractGameState": "Preview",
                            "codedGameState": "S",
                            "detailedState": "Scheduled",
                            "statusCode": "S",
                            "startTimeTBD": False,
                        },
                        "teams": {
                            "home": {"team": {"id": 119, "name": "Los Angeles Dodgers"}},
                            "away": {"team": {"id": 147, "name": "New York Yankees"}},
                        },
                    },
                ],
            }
        ]
    }

    games = normalize_schedule(raw, season=2027, valid_team_ids=valid_ids)
    assert len(games) == 2
    assert games[0].away_team_id is None

    resolved = filter_resolved_games(games, valid_team_ids=valid_ids)
    assert [g.game_pk for g in resolved] == [910002]


@pytest.mark.parametrize(
    ("status_obj", "expected"),
    [
        ({"abstractGameState": "Final", "codedGameState": "F", "statusCode": "F", "detailedState": "Final"}, "final"),
        ({"abstractGameState": "Final", "codedGameState": "F", "statusCode": "FR", "detailedState": "Completed Early"}, "final"),
        ({"abstractGameState": "Final", "codedGameState": "D", "statusCode": "DR", "detailedState": "Postponed"}, "postponed"),
        ({"abstractGameState": "Final", "codedGameState": "C", "statusCode": "CR", "detailedState": "Cancelled"}, "cancelled"),
        ({"abstractGameState": "Live", "codedGameState": "T", "statusCode": "TR", "detailedState": "Suspended: Rain"}, "suspended"),
        ({"abstractGameState": "Live", "codedGameState": "I", "statusCode": "I", "detailedState": "In Progress"}, "in_progress"),
        ({"abstractGameState": "Preview", "codedGameState": "S", "statusCode": "S", "detailedState": "Scheduled"}, "scheduled"),
        ({"abstractGameState": "Preview", "codedGameState": "P", "statusCode": "PW", "detailedState": "Warmup"}, "scheduled"),
    ],
)
def test_normalize_game_status(status_obj: dict[str, Any], expected: str) -> None:
    assert normalize_game_status(status_obj) == expected


def test_archive_season_roundtrip_via_local_storage(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    provider = _StaticFixtureProvider(
        _load_json("mlb_teams_2024.json"),
        _load_json("mlb_schedule_anomalies_2024.json"),
    )

    written = archive_season(2024, provider, storage)
    key = archive_games_key(2024)
    assert storage.exists(key)

    # Verify exact PyArrow Parquet schema matches the 22 canonical columns.
    table = pq.read_table(tmp_path / key)
    assert table.schema.names == GAMES_PARQUET_SCHEMA.names

    loaded = load_archived_season(2024, storage)
    assert loaded == written
    assert len(loaded) == 8
