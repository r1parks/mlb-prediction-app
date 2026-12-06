"""Unit tests for pipeline.games shared predicates, outcome extraction, and date helpers."""

from __future__ import annotations

import pytest

from pipeline.games import (
    chronological_key,
    game_winner_loser,
    is_completed_regular_game,
    utc_datetime_to_eastern_date,
)
from pipeline.ingest.normalize import Game


def _game(**overrides: object) -> Game:
    defaults: dict[str, object] = dict(
        game_pk=1,
        season=2024,
        date="2024-06-15",
        completion_date="2024-06-15",
        game_datetime="2024-06-15T23:05:00Z",
        start_time_tbd=False,
        game_number=1,
        game_type="R",
        series_description="Regular Season",
        venue_id=1,
        home_team_id=147,
        away_team_id=110,
        status="final",
        home_runs=5,
        away_runs=3,
        home_hits=None,
        away_hits=None,
        home_errors=None,
        away_errors=None,
        innings=9,
        home_starter_id=None,
        away_starter_id=None,
    )
    defaults.update(overrides)
    return Game(**defaults)  # type: ignore[arg-type]


def test_game_winner_loser_validation_and_outcomes() -> None:
    assert game_winner_loser(_game(home_runs=5, away_runs=3)) == (147, 110)
    assert game_winner_loser(_game(home_runs=2, away_runs=6)) == (110, 147)

    with pytest.raises(ValueError, match="unresolved team IDs"):
        game_winner_loser(_game(home_team_id=None))

    with pytest.raises(ValueError, match="missing final score"):
        game_winner_loser(_game(home_runs=None))

    with pytest.raises(ValueError, match="ended in a tie"):
        game_winner_loser(_game(home_runs=4, away_runs=4))


def test_is_completed_regular_game_and_chronological_key() -> None:
    reg_final = _game(game_pk=1, completion_date="2024-06-15")
    assert is_completed_regular_game(reg_final)
    assert is_completed_regular_game(reg_final, as_of_date="2024-06-16")
    assert not is_completed_regular_game(reg_final, as_of_date="2024-06-15")

    assert not is_completed_regular_game(_game(game_type="W"))
    assert not is_completed_regular_game(_game(status="scheduled", completion_date=None))

    # A corrupted/tied official final regular game raises consistently instead of silently skipping.
    with pytest.raises(ValueError, match="ended in a tie"):
        is_completed_regular_game(_game(home_runs=3, away_runs=3))

    g1 = _game(game_pk=10, date="2024-06-15", completion_date="2024-06-15", game_number=1)
    g2 = _game(game_pk=11, date="2024-06-15", completion_date="2024-06-15", game_number=2)
    assert chronological_key(g1) < chronological_key(g2)


def test_utc_datetime_to_eastern_date_handles_west_coast_night_games() -> None:
    # 7:10 PM PT on Aug 30, 2024 = 10:10 PM EDT Aug 30 = 02:10 UTC Aug 31.
    assert utc_datetime_to_eastern_date("2024-08-31T02:10:00Z") == "2024-08-30"
    # Timezone-naive ISO string treated as UTC.
    assert utc_datetime_to_eastern_date("2024-08-31T02:10:00") == "2024-08-30"
    # Afternoon East Coast game stays on same date.
    assert utc_datetime_to_eastern_date("2024-08-26T18:05:00Z") == "2024-08-26"
