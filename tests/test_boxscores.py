"""Unit tests for MLB boxscore normalization, Parquet archiving, and incremental resumption."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pipeline.ingest.base import MLBDataProvider
from pipeline.ingest.boxscores import (
    GameBoxscore,
    archive_season_boxscores,
    boxscores_from_parquet_bytes,
    boxscores_to_parquet_bytes,
    load_archived_boxscores,
    normalize_boxscore,
)
from pipeline.ingest.normalize import Game, games_to_parquet_bytes
from pipeline.storage import LocalStorage, archive_boxscores_key, archive_games_key


def _sample_boxscore_payload(
    *,
    home_starter_id: int = 684007,
    home_relievers: list[int] | None = None,
    away_starter_id: int = 543037,
) -> dict[str, Any]:
    relievers = [668338, 657277] if home_relievers is None else home_relievers
    home_players: dict[str, Any] = {
        f"ID{home_starter_id}": {
            "person": {"id": home_starter_id, "fullName": "Starter Home"},
            "stats": {
                "pitching": {
                    "gamesStarted": 1,
                    "outs": 18,
                    "battersFaced": 24,
                    "runs": 2,
                    "earnedRuns": 2,
                    "hits": 5,
                    "doubles": 1,
                    "triples": 0,
                    "homeRuns": 1,
                    "strikeOuts": 7,
                    "baseOnBalls": 1,
                    "intentionalWalks": 0,
                    "hitByPitch": 1,
                    "pitchesThrown": 96,
                    "strikes": 64,
                    "groundOuts": 5,
                    "flyOuts": 4,
                    "lineOuts": 2,
                    "popOuts": 0,
                    "airOuts": 6,
                }
            },
        }
    }
    for idx, rpid in enumerate(relievers):
        home_players[f"ID{rpid}"] = {
            "person": {"id": rpid, "fullName": f"Reliever {idx + 1}"},
            "stats": {
                "pitching": {
                    "gamesStarted": 0,
                    "outs": 3,
                    "battersFaced": 4,
                    "runs": 1 if idx == 0 else 0,
                    "earnedRuns": 1 if idx == 0 else 0,
                    "hits": 1,
                    "homeRuns": 0,
                    "strikeOuts": 2,
                    "baseOnBalls": 1,
                    "intentionalWalks": 0,
                    "hitByPitch": 0,
                    "numberOfPitches": 18,
                    "strikes": 11,
                    "groundOuts": 1,
                    "airOuts": 0,
                }
            },
        }

    return {
        "teams": {
            "home": {
                "pitchers": [home_starter_id, *relievers],
                "players": home_players,
                "teamStats": {
                    "batting": {
                        "plateAppearances": 38,
                        "atBats": 32,
                        "runs": 5,
                        "hits": 9,
                        "doubles": 2,
                        "triples": 1,
                        "homeRuns": 1,
                        "totalBases": 16,
                        "baseOnBalls": 4,
                        "intentionalWalks": 1,
                        "hitByPitch": 1,
                        "strikeOuts": 6,
                        "sacFlies": 1,
                        "sacBunts": 0,
                        "groundIntoDoublePlay": 1,
                        "stolenBases": 2,
                        "caughtStealing": 0,
                        "groundOuts": 10,
                        "flyOuts": 4,
                        "lineOuts": 2,
                        "popOuts": 1,
                        "airOuts": 7,
                        # Intentionally misleading season-to-date rate string (must be ignored!)
                        "ops": ".999",
                    },
                    "pitching": {"wildPitches": 1, "passedBall": 0},
                    "fielding": {"errors": 1, "passedBall": 0},
                },
            },
            "away": {
                "pitchers": [away_starter_id],
                "players": {
                    f"ID{away_starter_id}": {
                        "person": {"id": away_starter_id, "fullName": "Complete Game Away"},
                        "stats": {
                            "pitching": {
                                "gamesStarted": 1,
                                "outs": 24,
                                "battersFaced": 35,
                                "runs": 5,
                                "earnedRuns": 4,
                                "hits": 9,
                                "doubles": 2,
                                "triples": 1,
                                "homeRuns": 1,
                                "strikeOuts": 6,
                                "baseOnBalls": 4,
                                "intentionalWalks": 1,
                                "hitByPitch": 1,
                                "pitchesThrown": 112,
                                "strikes": 72,
                                "groundOuts": 10,
                                "flyOuts": 4,
                                "lineOuts": 2,
                                "popOuts": 1,
                                "airOuts": 7,
                            }
                        },
                    }
                },
                "teamStats": {
                    "batting": {
                        "plateAppearances": 32,
                        "atBats": 29,
                        "runs": 3,
                        "hits": 7,
                        "doubles": 1,
                        "triples": 0,
                        "homeRuns": 1,
                        "totalBases": 11,
                        "baseOnBalls": 2,
                        "intentionalWalks": 0,
                        "hitByPitch": 1,
                        "strikeOuts": 11,
                        "sacFlies": 0,
                        "sacBunts": 0,
                        "groundIntoDoublePlay": 0,
                        "stolenBases": 0,
                        "caughtStealing": 1,
                        "groundOuts": 7,
                        "flyOuts": 4,
                        "lineOuts": 2,
                        "popOuts": 0,
                        "airOuts": 6,
                    },
                    "pitching": {"wildPitches": 0, "passedBall": 1},
                    "fielding": {"errors": 2, "passedBall": 1},
                },
            },
        }
    }


def test_normalize_boxscore_splits_batting_starter_bullpen_and_complete_game() -> None:
    raw = _sample_boxscore_payload()
    row = normalize_boxscore(746865, 2024, raw)

    assert row.game_pk == 746865
    assert row.season == 2024

    # Home team batting counting stats -> exact single-game OBP / SLG / OPS derivable.
    assert row.home_bat_pa == 38
    assert row.home_bat_ab == 32
    assert row.home_bat_h == 9
    assert row.home_bat_tb == 16
    assert row.home_bat_bb == 4
    assert row.home_bat_hbp == 1
    assert row.home_bat_sf == 1
    assert row.home_bat_so == 6
    single_game_obp = (row.home_bat_h + row.home_bat_bb + row.home_bat_hbp) / (
        row.home_bat_ab + row.home_bat_bb + row.home_bat_hbp + row.home_bat_sf
    )
    single_game_slg = row.home_bat_tb / row.home_bat_ab
    assert round(single_game_obp + single_game_slg, 3) == round(14 / 38 + 16 / 32, 3)

    # Home starter vs bullpen split (2 relievers summed cleanly).
    assert row.home_sp_id == 684007
    assert row.home_sp_outs == 18
    assert row.home_sp_so == 7
    assert row.home_sp_pitches == 96
    assert row.home_bp_n_relievers == 2
    assert row.home_bp_outs == 6
    assert row.home_bp_so == 4
    assert row.home_bp_bb == 2
    assert row.home_bp_r == 1
    assert row.home_bp_pitches == 36
    assert row.home_fld_errors == 1
    assert row.home_fld_wild_pitches == 1

    # Away complete game: 0 relievers, all bullpen counts 0.
    assert row.away_sp_id == 543037
    assert row.away_sp_outs == 24
    assert row.away_bp_n_relievers == 0
    assert row.away_bp_outs == 0
    assert row.away_bp_pitches == 0
    assert row.away_fld_errors == 2
    assert row.away_fld_passed_balls == 1


def test_boxscores_parquet_roundtrip_and_resumable_archiver(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)

    # Seed an archived season with 2 final games and 1 cancelled game (must be skipped).
    games = [
        Game(
            game_pk=1001, season=2024, date="2024-04-01", completion_date="2024-04-01",
            game_datetime="2024-04-01T23:05:00Z", start_time_tbd=False, game_number=1,
            game_type="R", series_description="Regular Season", venue_id=3313,
            home_team_id=147, away_team_id=110, status="final",
            home_runs=5, away_runs=3, home_hits=9, away_hits=7, home_errors=1, away_errors=2,
            innings=9, home_starter_id=684007, away_starter_id=543037,
        ),
        Game(
            game_pk=1002, season=2024, date="2024-04-02", completion_date="2024-04-02",
            game_datetime="2024-04-02T23:05:00Z", start_time_tbd=False, game_number=1,
            game_type="R", series_description="Regular Season", venue_id=3313,
            home_team_id=147, away_team_id=110, status="final",
            home_runs=4, away_runs=1, home_hits=8, away_hits=5, home_errors=0, away_errors=0,
            innings=9, home_starter_id=684007, away_starter_id=543037,
        ),
        Game(
            game_pk=1003, season=2024, date="2024-09-29", completion_date=None,
            game_datetime="2024-09-29T19:05:00Z", start_time_tbd=False, game_number=1,
            game_type="R", series_description="Regular Season", venue_id=3313,
            home_team_id=147, away_team_id=110, status="cancelled",
            home_runs=None, away_runs=None, home_hits=None, away_hits=None,
            home_errors=None, away_errors=None, innings=None,
            home_starter_id=None, away_starter_id=None,
        ),
    ]
    storage.write_bytes(archive_games_key(2024), games_to_parquet_bytes(games))

    class _MockProvider(MLBDataProvider):
        def __init__(self) -> None:
            self.calls: list[int] = []

        def fetch_teams(self, season: int) -> dict[str, Any]:
            raise NotImplementedError

        def fetch_schedule(self, season: int, game_types: Any = ()) -> dict[str, Any]:
            raise NotImplementedError

        def fetch_standings(self, date: str, season: int | None = None) -> dict[str, Any]:
            raise NotImplementedError

        def fetch_boxscore(self, game_pk: int) -> dict[str, Any]:
            self.calls.append(game_pk)
            return _sample_boxscore_payload()

    provider = _MockProvider()

    # Pre-seed 1001 so resumable archive only fetches 1002!
    row_1001 = normalize_boxscore(1001, 2024, _sample_boxscore_payload())
    storage.write_bytes(archive_boxscores_key(2024), boxscores_to_parquet_bytes([row_1001]))

    fetched, total = archive_season_boxscores(2024, provider, storage, max_workers=2)
    assert fetched == 1
    assert total == 2
    assert provider.calls == [1002]

    loaded = load_archived_boxscores(2024, storage)
    assert sorted(loaded.keys()) == [1001, 1002]
    assert loaded[1001] == row_1001
    assert isinstance(loaded[1002], GameBoxscore)

    # Calling again is a zero-API-call no-op.
    provider.calls.clear()
    fetched2, total2 = archive_season_boxscores(2024, provider, storage, max_workers=2)
    assert fetched2 == 0
    assert total2 == 2
    assert provider.calls == []

    # Parquet bytes roundtrip on empty list also succeeds cleanly.
    assert boxscores_from_parquet_bytes(boxscores_to_parquet_bytes([])) == []

    # Malformed payload raises ValueError cleanly.
    with pytest.raises(ValueError, match="Malformed boxscore"):
        normalize_boxscore(999, 2024, {"bad": True})
