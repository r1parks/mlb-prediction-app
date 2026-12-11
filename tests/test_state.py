"""Unit and historical cross-check tests for pipeline.state (Step 3)."""

from __future__ import annotations

import gzip
import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from pipeline.ingest.normalize import Game, Team, normalize_teams
from pipeline.state import (
    PRESEASON_WINDOW_DAYS,
    derive_standings,
    determine_season_phase,
    get_opening_day,
    get_upcoming_window_games,
    is_world_series_decided,
    parse_mlb_standings_reference,
    partition_games_as_of,
    select_active_season,
    world_series_winner,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_2024_fixture_games() -> list[Game]:
    raw_bytes = gzip.decompress((FIXTURES_DIR / "games_2024.json.gz").read_bytes())
    return [Game(**row) for row in json.loads(raw_bytes)]


def _make_game(
    game_pk: int,
    *,
    season: int = 2024,
    game_date: str = "2024-06-15",
    completion_date: str | None = "2024-06-15",
    game_datetime: str | None = None,
    game_number: int = 1,
    game_type: str = "R",
    home_team_id: int | None = 147,
    away_team_id: int | None = 110,
    status: str = "final",
    home_runs: int | None = 5,
    away_runs: int | None = 3,
    start_time_tbd: bool = False,
) -> Game:
    return Game(
        game_pk=game_pk,
        season=season,
        date=game_date,
        completion_date=completion_date if status == "final" else None,
        game_datetime=game_datetime or f"{game_date}T23:05:00Z",
        start_time_tbd=start_time_tbd,
        game_number=game_number,
        game_type=game_type,
        series_description="Regular Season" if game_type == "R" else "Postseason",
        venue_id=1,
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        status=status,
        home_runs=home_runs if status == "final" else None,
        away_runs=away_runs if status == "final" else None,
        home_hits=None,
        away_hits=None,
        home_errors=None,
        away_errors=None,
        innings=9 if status == "final" else None,
        home_starter_id=None,
        away_starter_id=None,
    )


def _sample_teams(season: int = 2024) -> list[Team]:
    return [
        Team(147, "NYY", "New York Yankees", "AL", "AL East", season),
        Team(110, "BAL", "Baltimore Orioles", "AL", "AL East", season),
        Team(114, "CLE", "Cleveland Guardians", "AL", "AL Central", season),
        Team(119, "LAD", "Los Angeles Dodgers", "NL", "NL West", season),
    ]


def test_partition_games_strict_cutoff_suspended_postponed_and_cancelled() -> None:
    games = [
        _make_game(1, game_date="2024-06-25", completion_date="2024-06-25", home_runs=4, away_runs=2),
        _make_game(2, game_date="2024-06-27", completion_date="2024-06-27", home_runs=3, away_runs=1),
        _make_game(
            3,
            game_date="2024-06-26",
            completion_date="2024-08-26",
            game_datetime="2024-08-26T18:05:00Z",
            home_runs=1,
            away_runs=4,
        ),
        _make_game(4, game_date="2024-06-20", status="postponed"),
        _make_game(5, game_date="2024-09-29", status="cancelled"),
        _make_game(6, game_date="2024-07-01", status="scheduled"),
    ]

    p_jun27 = partition_games_as_of(games, "2024-06-27")
    assert [g.game_pk for g in p_jun27.completed_regular] == [1]
    assert {g.game_pk for g in p_jun27.remaining_regular} == {2, 3, 4, 6}
    assert [g.game_pk for g in p_jun27.cancelled_regular] == [5]

    p_aug26 = partition_games_as_of(games, "2024-08-26")
    assert {g.game_pk for g in p_aug26.completed_regular} == {1, 2}
    assert {g.game_pk for g in p_aug26.remaining_regular} == {3, 4, 6}

    p_aug27 = partition_games_as_of(games, "2024-08-27")
    assert {g.game_pk for g in p_aug27.completed_regular} == {1, 2, 3}
    assert {g.game_pk for g in p_aug27.remaining_regular} == {4, 6}


def test_partition_and_standings_error_branches() -> None:
    g = _make_game(1)
    with pytest.raises(ValueError, match="Duplicate game_pk"):
        partition_games_as_of([g, g], "2024-06-20")

    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        partition_games_as_of([g], "2024-6-20")

    with pytest.raises(ValueError, match="Invalid calendar date"):
        partition_games_as_of([g], "06/20/2024")

    with pytest.raises(ValueError, match="Invalid calendar date"):
        partition_games_as_of([g], "2024-02-30")

    with pytest.raises(ValueError, match="ended in a tie"):
        partition_games_as_of([_make_game(99, home_runs=3, away_runs=3)], "2024-06-20")

    with pytest.raises(ValueError, match="unresolved team IDs"):
        partition_games_as_of([_make_game(100, home_team_id=None)], "2024-06-20")

    with pytest.raises(ValueError, match="missing final score"):
        partition_games_as_of([_make_game(101, home_runs=None)], "2024-06-20")

    # Remaining game referencing an unknown team ID raises ValueError in derive_standings.
    p_unknown = partition_games_as_of(
        [_make_game(102, game_date="2024-06-25", home_team_id=999, away_team_id=147, status="scheduled")],
        "2024-06-20",
    )
    with pytest.raises(ValueError, match="unknown team_id"):
        derive_standings(_sample_teams(2024), p_unknown)


def test_derive_standings_wl_run_diff_remaining_and_tiebreaker_matrices() -> None:
    teams = _sample_teams(2024)
    games = [
        _make_game(1, game_date="2024-04-01", completion_date="2024-04-01", home_team_id=147, away_team_id=110, home_runs=5, away_runs=2),
        _make_game(2, game_date="2024-04-02", completion_date="2024-04-02", home_team_id=110, away_team_id=147, home_runs=4, away_runs=3),
        _make_game(3, game_date="2024-04-03", completion_date="2024-04-03", home_team_id=147, away_team_id=114, home_runs=6, away_runs=1),
        _make_game(4, game_date="2024-04-04", completion_date="2024-04-04", home_team_id=119, away_team_id=147, home_runs=7, away_runs=4),
        _make_game(5, game_date="2024-04-05", home_team_id=147, away_team_id=110, status="postponed"),
        _make_game(6, game_date="2024-04-10", home_team_id=114, away_team_id=119, status="scheduled"),
        _make_game(7, game_date="2024-09-29", home_team_id=114, away_team_id=110, status="cancelled"),
    ]

    partition = partition_games_as_of(games, "2024-04-06")
    standings = derive_standings(teams, partition)

    nyy = standings.records[147]
    assert (nyy.wins, nyy.losses, nyy.remaining_games) == (2, 2, 1)
    assert (nyy.runs_scored, nyy.runs_allowed, nyy.run_diff) == (18, 14, 4)
    assert standings.div_record(147) == (1, 1)
    assert standings.league_record(147) == (2, 1)
    assert standings.head_to_head(147, 110) == (1, 1)
    assert standings.head_to_head(147, 114) == (1, 0)
    assert standings.head_to_head(147, 119) == (0, 1)

    bal = standings.records[110]
    assert (bal.wins, bal.losses, bal.remaining_games, bal.run_diff) == (1, 1, 1, -2)
    assert standings.div_record(110) == (1, 1)
    assert standings.league_record(110) == (1, 1)

    cle = standings.records[114]
    assert (cle.wins, cle.losses, cle.remaining_games, cle.run_diff) == (0, 1, 1, -5)
    assert standings.div_record(114) == (0, 0)
    assert standings.league_record(114) == (0, 1)

    lad = standings.records[119]
    assert (lad.wins, lad.losses, lad.remaining_games, lad.run_diff) == (1, 0, 1, 3)
    assert standings.div_record(119) == (0, 0)
    assert standings.league_record(119) == (0, 0)


def test_select_active_season_preseason_14_day_boundary_and_december_offseason() -> None:
    assert select_active_season("2027-01-15", "2027-03-24") == 2026
    assert select_active_season("2027-03-09", "2027-03-24") == 2026
    assert select_active_season("2027-03-10", "2027-03-24") == 2027
    assert select_active_season("2027-03-24", "2027-03-24") == 2027
    assert select_active_season("2026-12-06", "2026-03-25") == 2026
    assert PRESEASON_WINDOW_DAYS == 14

    with pytest.raises(ValueError, match="must belong to calendar year"):
        select_active_season("2026-12-06", "2027-03-24")


def test_season_phase_state_machine_all_four_phases_and_mets_braves_sept30() -> None:
    games = [
        _make_game(1, game_date="2024-03-20", completion_date="2024-03-20", home_team_id=119, away_team_id=147, home_runs=5, away_runs=2),
        _make_game(2, game_date="2024-09-29", home_team_id=114, away_team_id=110, status="cancelled"),
        _make_game(3, game_date="2024-09-30", completion_date="2024-09-30", game_number=1, home_team_id=147, away_team_id=110, home_runs=7, away_runs=8),
        _make_game(4, game_date="2024-09-30", completion_date="2024-09-30", game_number=2, home_team_id=147, away_team_id=110, home_runs=3, away_runs=0),
        _make_game(10, game_type="F", game_date="2024-10-01", completion_date="2024-10-01", home_team_id=147, away_team_id=110, home_runs=4, away_runs=2),
        _make_game(21, game_type="W", game_date="2024-10-25", completion_date="2024-10-25", home_team_id=119, away_team_id=147, home_runs=6, away_runs=3),
        _make_game(22, game_type="W", game_date="2024-10-26", completion_date="2024-10-26", home_team_id=119, away_team_id=147, home_runs=4, away_runs=2),
        _make_game(23, game_type="W", game_date="2024-10-28", completion_date="2024-10-28", home_team_id=147, away_team_id=119, home_runs=2, away_runs=4),
        _make_game(24, game_type="W", game_date="2024-10-29", completion_date="2024-10-29", home_team_id=147, away_team_id=119, home_runs=11, away_runs=4),
        _make_game(25, game_type="W", game_date="2024-10-30", completion_date="2024-10-30", home_team_id=147, away_team_id=119, home_runs=6, away_runs=7),
    ]

    assert get_opening_day(games) == "2024-03-20"
    assert determine_season_phase(partition_games_as_of(games, "2024-03-05")) == "offseason"
    assert determine_season_phase(partition_games_as_of(games, "2024-03-06")) == "preseason"
    assert determine_season_phase(partition_games_as_of(games, "2024-03-20")) == "preseason"
    assert determine_season_phase(partition_games_as_of(games, "2024-03-21")) == "regular_season"
    assert determine_season_phase(partition_games_as_of(games, "2024-09-30")) == "regular_season"

    p_oct1 = partition_games_as_of(games, "2024-10-01")
    assert determine_season_phase(p_oct1) == "postseason"
    assert not is_world_series_decided(p_oct1.completed_postseason)

    p_oct30 = partition_games_as_of(games, "2024-10-30")
    assert determine_season_phase(p_oct30) == "postseason"
    assert world_series_winner(p_oct30.completed_postseason) is None

    p_oct31 = partition_games_as_of(games, "2024-10-31")
    assert determine_season_phase(p_oct31) == "offseason"
    assert world_series_winner(p_oct31.completed_postseason) == 119
    assert determine_season_phase(partition_games_as_of(games, "2024-12-06")) == "offseason"


def test_stale_uncancelled_postponed_game_after_postseason_starts_warns_and_advances(
    caplog: pytest.LogCaptureFixture,
) -> None:
    games = [
        _make_game(1, game_date="2024-03-28", completion_date="2024-03-28"),
        # Stale rainout that MLB forgot to flip from Postponed to Cancelled
        _make_game(2, game_date="2024-09-28", status="postponed"),
        # Wild Card Game 1 has already completed on Oct 1
        _make_game(10, game_type="F", game_date="2024-10-01", completion_date="2024-10-01"),
    ]
    p_oct2 = partition_games_as_of(games, "2024-10-02")
    with caplog.at_level(logging.WARNING):
        phase = determine_season_phase(p_oct2)
    assert phase == "postseason"
    assert "stale un-cancelled postponed" in caplog.text


def test_upcoming_window_games_handles_backfill_and_west_coast_suspended_resumptions() -> None:
    games = [
        _make_game(1, game_date="2024-08-24", status="scheduled"),
        _make_game(2, game_date="2024-08-30", status="scheduled"),  # +6 days (inside 7d & 14d)
        _make_game(3, game_date="2024-09-06", status="scheduled"),  # +13 days (inside 14d, outside 7d)
        _make_game(4, game_date="2024-09-07", status="scheduled"),  # +14 days (outside 14d)
        # Backfilled archived suspended game (status='final', date='2024-06-26', completion_date='2024-08-26')
        _make_game(
            746942,
            game_date="2024-06-26",
            completion_date="2024-08-26",
            game_datetime="2024-08-26T18:05:00Z",
            status="final",
            home_runs=1,
            away_runs=4,
        ),
        # Live West Coast suspended resumption: 7:10 PM PT on Aug 30 = 02:10Z on Aug 31 (still inside Aug 24-30!)
        _make_game(
            746999,
            game_date="2024-06-20",
            game_datetime="2024-08-31T02:10:00Z",
            status="suspended",
        ),
        # Postponed game awaiting makeup date (old date, no resumption date -> NOT in upcoming window)
        _make_game(747000, game_date="2024-06-10", status="postponed"),
        # Postseason resolved & TBD games
        _make_game(10, game_type="L", game_date="2024-10-12", status="scheduled", home_team_id=147, away_team_id=114),
        _make_game(11, game_type="L", game_date="2024-10-13", status="scheduled", home_team_id=147, away_team_id=None),
    ]

    p_reg = partition_games_as_of(games, "2024-08-24")
    # Default 14-day window includes +13 days (pk=3) and excludes +14 days (pk=4)
    upcoming_reg_14 = get_upcoming_window_games(p_reg, "regular_season")
    assert [g.game_pk for g in upcoming_reg_14] == [1, 746942, 2, 746999, 3]
    # Explicit 7-day window excludes +13 days (pk=3)
    upcoming_reg_7 = get_upcoming_window_games(p_reg, "regular_season", window_days=7)
    assert [g.game_pk for g in upcoming_reg_7] == [1, 746942, 2, 746999]

    # Postseason resolved & TBD games (with DS clinched for teams 147 and 114 so L is knowable)
    ds_clinch = [
        _make_game(100, game_type="D", game_date="2024-10-05", completion_date="2024-10-05", home_team_id=147, away_team_id=110, home_runs=5, away_runs=1),
        _make_game(101, game_type="D", game_date="2024-10-06", completion_date="2024-10-06", home_team_id=147, away_team_id=110, home_runs=5, away_runs=1),
        _make_game(102, game_type="D", game_date="2024-10-08", completion_date="2024-10-08", home_team_id=110, away_team_id=147, home_runs=1, away_runs=5),
        _make_game(103, game_type="D", game_date="2024-10-05", completion_date="2024-10-05", home_team_id=114, away_team_id=119, home_runs=5, away_runs=1),
        _make_game(104, game_type="D", game_date="2024-10-06", completion_date="2024-10-06", home_team_id=114, away_team_id=119, home_runs=5, away_runs=1),
        _make_game(105, game_type="D", game_date="2024-10-08", completion_date="2024-10-08", home_team_id=119, away_team_id=114, home_runs=1, away_runs=5),
    ]
    p_post = partition_games_as_of(games + ds_clinch, "2024-10-12")
    upcoming_post = get_upcoming_window_games(p_post, "postseason")
    assert [g.game_pk for g in upcoming_post] == [10]
    assert get_upcoming_window_games(p_post, "offseason") == []


def test_backfill_postseason_upcoming_window_has_zero_opponent_leakage() -> None:
    """Regression test for Bug #1: archived DS/LCS/WS games must not appear before feeding rounds clinch."""
    from pipeline.state import is_season_archive_complete

    games_2024 = _load_2024_fixture_games()
    assert is_season_archive_complete(games_2024)
    # Truncated mid-season schedule is NOT complete.
    partial_2024 = [
        g if (g.completion_date and g.completion_date < "2024-07-01") else _make_game(g.game_pk, game_date=g.date, status="scheduled")
        for g in games_2024
        if g.game_type == "R"
    ]
    assert not is_season_archive_complete(partial_2024)

    # 1. Oct 1 (before any WC game played): ONLY Wild Card (F) games may appear — zero DS/LCS/WS!
    p_oct1 = partition_games_as_of(games_2024, "2024-10-01")
    win_oct1 = get_upcoming_window_games(p_oct1, "postseason")
    assert len(win_oct1) > 0
    assert {g.game_type for g in win_oct1} == {"F"}

    # 2. Oct 3 (3 WC series clinched 2-0 on Oct 2; NYM@MIL is 1-1 heading into Game 3):
    #    DET@CLE, KC@NYY, SD@LAD DS games are now knowable, but NYM@PHI DS MUST NOT leak!
    p_oct3 = partition_games_as_of(games_2024, "2024-10-03")
    win_oct3 = get_upcoming_window_games(p_oct3, "postseason")
    ds_matchups_oct3 = {
        frozenset({g.home_team_id, g.away_team_id})
        for g in win_oct3
        if g.game_type == "D"
    }
    assert frozenset({143, 121}) not in ds_matchups_oct3  # PHI vs NYM still undecided!
    assert frozenset({147, 118}) in ds_matchups_oct3      # NYY vs KC already clinched!

    # 3. Oct 11 (before NLDS G5 SD@LAD and ALDS G5 DET@CLE): ZERO LCS games may appear!
    p_oct11 = partition_games_as_of(games_2024, "2024-10-11")
    win_oct11 = get_upcoming_window_games(p_oct11, "postseason")
    assert all(g.game_type == "D" for g in win_oct11)

    # 4. Oct 13 (both DS G5s finished): LCS matchups are now knowable!
    p_oct13 = partition_games_as_of(games_2024, "2024-10-13")
    win_oct13 = get_upcoming_window_games(p_oct13, "postseason")
    assert len(win_oct13) > 0
    assert {g.game_type for g in win_oct13} == {"L"}


def test_2024_season_matches_official_mlb_standings_100_percent() -> None:
    """Offline 30-team cross-check of 2024 derived standings vs. real MLB /standings fixtures.

    Runs unconditionally in CI from tests/fixtures/games_2024.json.gz + mlb_standings_2024_samples.json.
    """
    games_2024 = _load_2024_fixture_games()
    teams_2024 = normalize_teams(
        json.loads((FIXTURES_DIR / "mlb_teams_2024.json").read_text(encoding="utf-8")),
        season=2024,
    )
    mlb_samples: dict[str, Any] = json.loads(
        (FIXTURES_DIR / "mlb_standings_2024_samples.json").read_text(encoding="utf-8")
    )

    exact_match_dates = [
        "2024-03-28",
        "2024-05-01",
        "2024-05-22",
        "2024-08-26",
        "2024-09-29",
        "2024-09-30",
    ]
    for mlb_date in exact_match_dates:
        as_of = (date.fromisoformat(mlb_date) + timedelta(days=1)).isoformat()
        partition = partition_games_as_of(games_2024, as_of)
        derived = derive_standings(teams_2024, partition)
        expected = parse_mlb_standings_reference(mlb_samples[mlb_date])
        assert len(expected) == 30
        for tid, (exp_w, exp_l, exp_rd) in expected.items():
            rec = derived.records[tid]
            assert (rec.wins, rec.losses, rec.run_diff) == (exp_w, exp_l, exp_rd), (
                f"Mismatch on MLB date={mlb_date} (as_of={as_of}) for team {tid}: "
                f"derived=({rec.wins}-{rec.losses}, rd={rec.run_diff}) vs "
                f"mlb=({exp_w}-{exp_l}, rd={exp_rd})"
            )

    # On 2024-08-25 (day before pk=746942 TOR 4 @ BOS 1 resumed on Aug 26):
    # MLB's historical /standings retroactively leaks the Aug 26 final back to Jun 26,
    # whereas our completion_date < as_of cutoff intentionally keeps it in remaining_regular.
    p_aug26 = partition_games_as_of(games_2024, "2024-08-26")
    derived_aug26 = derive_standings(teams_2024, p_aug26)
    expected_aug25 = parse_mlb_standings_reference(mlb_samples["2024-08-25"])
    diffs = {
        tid
        for tid in expected_aug25
        if (
            derived_aug26.records[tid].wins,
            derived_aug26.records[tid].losses,
            derived_aug26.records[tid].run_diff,
        )
        != expected_aug25[tid]
    }
    assert diffs == {111, 141}
    assert any(g.game_pk == 746942 for g in p_aug26.remaining_regular)
    # Backfilled suspended game pk=746942 also appears in upcoming window on Aug 24!
    upcoming_aug24 = get_upcoming_window_games(
        partition_games_as_of(games_2024, "2024-08-24"), "regular_season"
    )
    assert any(g.game_pk == 746942 for g in upcoming_aug24)

    # Verify full 2024 season lifecycle transitions against the real 2024 schedule.
    assert get_opening_day(games_2024) == "2024-03-20"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-03-05")) == "offseason"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-03-06")) == "preseason"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-03-20")) == "preseason"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-03-21")) == "regular_season"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-09-30")) == "regular_season"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-10-01")) == "postseason"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-10-30")) == "postseason"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-10-31")) == "offseason"
