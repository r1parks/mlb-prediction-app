"""Unit and historical cross-check tests for pipeline.state (Step 3)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from pipeline.ingest.normalize import Game, Team, load_archived_season, normalize_teams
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
from pipeline.storage import LocalStorage, archive_games_key

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
ARCHIVE_DIR = REPO_ROOT / "data"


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
        # Completed before cutoff -> completed
        _make_game(1, game_date="2024-06-25", completion_date="2024-06-25", home_runs=4, away_runs=2),
        # Completed ON as_of -> remaining (strict < cutoff, zero lookahead)
        _make_game(2, game_date="2024-06-27", completion_date="2024-06-27", home_runs=3, away_runs=1),
        # Suspended Jun 26, resumed & completed Aug 26 -> remaining on Jun 27 and Aug 26, completed Aug 27
        _make_game(
            3,
            game_date="2024-06-26",
            completion_date="2024-08-26",
            game_datetime="2024-08-26T18:05:00Z",
            home_runs=1,
            away_runs=4,
        ),
        # Postponed game still awaiting a makeup date -> remaining
        _make_game(4, game_date="2024-06-20", status="postponed"),
        # Cancelled game -> terminal, excluded from completed and remaining
        _make_game(5, game_date="2024-09-29", status="cancelled"),
        # Future scheduled game -> remaining
        _make_game(6, game_date="2024-07-01", status="scheduled"),
    ]

    p_jun27 = partition_games_as_of(games, "2024-06-27")
    assert [g.game_pk for g in p_jun27.completed_regular] == [1]
    assert {g.game_pk for g in p_jun27.remaining_regular} == {2, 3, 4, 6}
    assert [g.game_pk for g in p_jun27.cancelled_regular] == [5]

    # Morning of resumption day (Aug 26): suspended game 3 is STILL remaining!
    p_aug26 = partition_games_as_of(games, "2024-08-26")
    assert {g.game_pk for g in p_aug26.completed_regular} == {1, 2}
    assert {g.game_pk for g in p_aug26.remaining_regular} == {3, 4, 6}

    # Morning after resumption day (Aug 27): suspended game 3 is NOW completed!
    p_aug27 = partition_games_as_of(games, "2024-08-27")
    assert {g.game_pk for g in p_aug27.completed_regular} == {1, 2, 3}
    assert {g.game_pk for g in p_aug27.remaining_regular} == {4, 6}


def test_partition_rejects_duplicate_pks_bad_dates_and_ties() -> None:
    g = _make_game(1)
    with pytest.raises(ValueError, match="Duplicate game_pk"):
        partition_games_as_of([g, g], "2024-06-20")

    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        partition_games_as_of([g], "2024-6-20")

    with pytest.raises(ValueError, match="Invalid calendar date"):
        partition_games_as_of([g], "06/20/2024")

    with pytest.raises(ValueError, match="Invalid calendar date"):
        partition_games_as_of([g], "2024-02-30")

    tie_game = _make_game(99, home_runs=3, away_runs=3)
    with pytest.raises(ValueError, match="ended in a tie"):
        partition_games_as_of([tie_game], "2024-06-20")


def test_derive_standings_wl_run_diff_remaining_and_tiebreaker_matrices() -> None:
    teams = _sample_teams(2024)
    games = [
        # Intradivision (AL East): NYY beats BAL 5-2
        _make_game(1, game_date="2024-04-01", completion_date="2024-04-01", home_team_id=147, away_team_id=110, home_runs=5, away_runs=2),
        # Intradivision (AL East): BAL beats NYY 4-3
        _make_game(2, game_date="2024-04-02", completion_date="2024-04-02", home_team_id=110, away_team_id=147, home_runs=4, away_runs=3),
        # Intraleague cross-division (AL East vs AL Central): NYY beats CLE 6-1
        _make_game(3, game_date="2024-04-03", completion_date="2024-04-03", home_team_id=147, away_team_id=114, home_runs=6, away_runs=1),
        # Interleague (AL East vs NL West): LAD beats NYY 7-4
        _make_game(4, game_date="2024-04-04", completion_date="2024-04-04", home_team_id=119, away_team_id=147, home_runs=7, away_runs=4),
        # Remaining postponed game awaiting makeup (NYY vs BAL)
        _make_game(5, game_date="2024-04-05", home_team_id=147, away_team_id=110, status="postponed"),
        # Remaining scheduled game (CLE vs LAD)
        _make_game(6, game_date="2024-04-10", home_team_id=114, away_team_id=119, status="scheduled"),
        # Cancelled game (CLE vs BAL) -> NOT counted in remaining_games
        _make_game(7, game_date="2024-09-29", home_team_id=114, away_team_id=110, status="cancelled"),
    ]

    partition = partition_games_as_of(games, "2024-04-06")
    standings = derive_standings(teams, partition)

    nyy = standings.records[147]
    assert (nyy.wins, nyy.losses, nyy.remaining_games) == (2, 2, 1)
    assert (nyy.runs_scored, nyy.runs_allowed, nyy.run_diff) == (18, 14, 4)
    assert standings.div_record(147) == (1, 1)      # vs BAL only
    assert standings.league_record(147) == (2, 1)   # vs BAL (1-1) + CLE (1-0), excludes LAD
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
    assert standings.league_record(119) == (0, 0)  # Interleague win is not intraleague


def test_select_active_season_preseason_14_day_boundary_and_december_offseason() -> None:
    # 2027 Opening Day is 2027-03-24 -> preseason window starts 2027-03-10.
    assert select_active_season("2027-01-15", "2027-03-24") == 2026
    assert select_active_season("2027-03-09", "2027-03-24") == 2026
    assert select_active_season("2027-03-10", "2027-03-24") == 2027
    assert select_active_season("2027-03-24", "2027-03-24") == 2027

    # In December 2026 (calendar year 2026), active season stays 2026 (offseason).
    assert select_active_season("2026-12-06", "2026-03-25") == 2026
    assert PRESEASON_WINDOW_DAYS == 14

    with pytest.raises(ValueError, match="must belong to calendar year"):
        select_active_season("2026-12-06", "2027-03-24")


def test_season_phase_state_machine_all_four_phases_and_mets_braves_sept30() -> None:
    games = [
        # Opening Day Mar 20
        _make_game(1, game_date="2024-03-20", completion_date="2024-03-20", home_team_id=119, away_team_id=147, home_runs=5, away_runs=2),
        # Late-September cancelled game (treated as terminal)
        _make_game(2, game_date="2024-09-29", home_team_id=114, away_team_id=110, status="cancelled"),
        # Mets-Braves Sept 30 makeup doubleheader (2 regular-season games on Sep 30)
        _make_game(3, game_date="2024-09-30", completion_date="2024-09-30", game_number=1, home_team_id=147, away_team_id=110, home_runs=7, away_runs=8),
        _make_game(4, game_date="2024-09-30", completion_date="2024-09-30", game_number=2, home_team_id=147, away_team_id=110, home_runs=3, away_runs=0),
        # Postseason already on schedule starting Oct 1, plus World Series (LAD wins 4-1 on Oct 30)
        _make_game(10, game_type="F", game_date="2024-10-01", completion_date="2024-10-01", home_team_id=147, away_team_id=110, home_runs=4, away_runs=2),
        _make_game(21, game_type="W", game_date="2024-10-25", completion_date="2024-10-25", home_team_id=119, away_team_id=147, home_runs=6, away_runs=3),
        _make_game(22, game_type="W", game_date="2024-10-26", completion_date="2024-10-26", home_team_id=119, away_team_id=147, home_runs=4, away_runs=2),
        _make_game(23, game_type="W", game_date="2024-10-28", completion_date="2024-10-28", home_team_id=147, away_team_id=119, home_runs=2, away_runs=4),
        _make_game(24, game_type="W", game_date="2024-10-29", completion_date="2024-10-29", home_team_id=147, away_team_id=119, home_runs=11, away_runs=4),
        _make_game(25, game_type="W", game_date="2024-10-30", completion_date="2024-10-30", home_team_id=147, away_team_id=119, home_runs=6, away_runs=7),
    ]

    assert get_opening_day(games) == "2024-03-20"

    # 15 days before Opening Day -> offseason
    assert determine_season_phase(partition_games_as_of(games, "2024-03-05")) == "offseason"
    # 14 days before Opening Day -> preseason
    assert determine_season_phase(partition_games_as_of(games, "2024-03-06")) == "preseason"
    # Opening Day morning (0 completed R games) -> preseason
    assert determine_season_phase(partition_games_as_of(games, "2024-03-20")) == "preseason"
    # Day after Opening Day -> regular_season
    assert determine_season_phase(partition_games_as_of(games, "2024-03-21")) == "regular_season"
    # Sept 30 morning (2 makeup R games still remaining despite postseason schedule present) -> regular_season!
    assert determine_season_phase(partition_games_as_of(games, "2024-09-30")) == "regular_season"
    # Oct 1 morning (0 remaining R games, cancelled game treated as terminal, WS undecided) -> postseason!
    p_oct1 = partition_games_as_of(games, "2024-10-01")
    assert determine_season_phase(p_oct1) == "postseason"
    assert not is_world_series_decided(p_oct1.completed_postseason)
    # Oct 30 morning (LAD leads WS 3-1, not yet clinched) -> postseason
    p_oct30 = partition_games_as_of(games, "2024-10-30")
    assert determine_season_phase(p_oct30) == "postseason"
    assert world_series_winner(p_oct30.completed_postseason) is None
    # Oct 31 morning (LAD won 4th WS game on Oct 30) -> offseason!
    p_oct31 = partition_games_as_of(games, "2024-10-31")
    assert determine_season_phase(p_oct31) == "offseason"
    assert world_series_winner(p_oct31.completed_postseason) == 119
    # December 2024 -> still offseason
    assert determine_season_phase(partition_games_as_of(games, "2024-12-06")) == "offseason"


def test_upcoming_window_games_filters_by_phase_window_and_tbd() -> None:
    games = [
        _make_game(1, game_date="2024-06-15", status="scheduled"),
        _make_game(2, game_date="2024-06-21", status="scheduled"),  # +6 days (inclusive)
        _make_game(3, game_date="2024-06-22", status="scheduled"),  # +7 days (outside 7-day window)
        # Suspended game started Jun 10, scheduled to resume Jun 18 (inside window)
        _make_game(
            4,
            game_date="2024-06-10",
            game_datetime="2024-06-18T18:05:00Z",
            status="suspended",
        ),
        # Postseason resolved & TBD games
        _make_game(10, game_type="L", game_date="2024-10-12", status="scheduled", home_team_id=147, away_team_id=114),
        _make_game(11, game_type="L", game_date="2024-10-13", status="scheduled", home_team_id=147, away_team_id=None),
    ]

    p_reg = partition_games_as_of(games, "2024-06-15")
    upcoming_reg = get_upcoming_window_games(p_reg, "regular_season")
    assert {g.game_pk for g in upcoming_reg} == {1, 2, 4}

    p_post = partition_games_as_of(games, "2024-10-12")
    upcoming_post = get_upcoming_window_games(p_post, "postseason")
    assert [g.game_pk for g in upcoming_post] == [10]  # TBD game 11 excluded

    assert get_upcoming_window_games(p_post, "offseason") == []


def test_2024_archived_season_matches_official_mlb_standings_100_percent() -> None:
    """Cross-check schedule-derived standings on real 2024 dates against MLB /standings fixtures.

    MLB /standings?date=D reflects standings through end of date D, which corresponds
    to our --as-of (D + 1 day) cutoff (completion_date < D + 1 day).
    """
    storage = LocalStorage(ARCHIVE_DIR)
    if not storage.exists(archive_games_key(2024)):
        pytest.skip("Run `python -m pipeline.run_daily --archive-season 2024` to enable archive cross-check")

    games_2024 = load_archived_season(2024, storage)
    teams_2024 = normalize_teams(
        json.loads((FIXTURES_DIR / "mlb_teams_2024.json").read_text(encoding="utf-8")),
        season=2024,
    )
    mlb_samples: dict[str, Any] = json.loads(
        (FIXTURES_DIR / "mlb_standings_2024_samples.json").read_text(encoding="utf-8")
    )

    # Dates with zero unfinished suspended games straddling the date must match MLB 100% across all 30 teams.
    exact_match_dates = [
        "2024-03-28",  # Domestic Opening Day
        "2024-05-01",  # Early regular season
        "2024-05-22",  # Day Orioles-Cardinals suspended game resumed
        "2024-08-26",  # Day Blue Jays @ Red Sox suspended game completed
        "2024-09-29",  # Eve of Mets-Braves Sept 30 DH + Astros/Guardians cancelled rainout
        "2024-09-30",  # Final day of 2024 regular season after Mets-Braves DH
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

    # On 2024-08-25 (day BEFORE pk=746942 TOR 4 @ BOS 1 resumed on Aug 26):
    # MLB's historical /standings retroactively leaks the Aug 26 final back to Jun 26,
    # whereas our completion_date < as_of cutoff intentionally excludes the unfinished game.
    as_of_aug26 = "2024-08-26"
    p_aug26 = partition_games_as_of(games_2024, as_of_aug26)
    derived_aug26 = derive_standings(teams_2024, p_aug26)
    expected_aug25 = parse_mlb_standings_reference(mlb_samples["2024-08-25"])
    diffs = {
        tid: (
            (derived_aug26.records[tid].wins, derived_aug26.records[tid].losses, derived_aug26.records[tid].run_diff),
            expected_aug25[tid],
        )
        for tid in expected_aug25
        if (
            derived_aug26.records[tid].wins,
            derived_aug26.records[tid].losses,
            derived_aug26.records[tid].run_diff,
        )
        != expected_aug25[tid]
    }
    assert set(diffs.keys()) == {111, 141}  # Only BOS and TOR from unfinished pk=746942
    assert any(g.game_pk == 746942 for g in p_aug26.remaining_regular)

    # Verify full 2024 season lifecycle transitions against the real archived schedule.
    assert get_opening_day(games_2024) == "2024-03-20"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-03-05")) == "offseason"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-03-06")) == "preseason"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-03-20")) == "preseason"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-03-21")) == "regular_season"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-09-30")) == "regular_season"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-10-01")) == "postseason"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-10-30")) == "postseason"
    assert determine_season_phase(partition_games_as_of(games_2024, "2024-10-31")) == "offseason"
