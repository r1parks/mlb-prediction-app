"""Unit tests for Version 2 pipeline features: Strength Rating, TeamAggregateStats, and 14-day snapshots."""

from __future__ import annotations

import math
from typing import Any

import pytest

from pipeline.export.validators import PublishValidationError, validate_serialized_standings_conservation
from pipeline.ingest.boxscores import GameBoxscore
from pipeline.ingest.normalize import Game, Team
from pipeline.model.base import Predictor
from pipeline.model.strength import compute_strength_ratings
from pipeline.state import FIP_CONSTANT, derive_team_stats, partition_games_as_of


def _make_team(team_id: int, abbr: str) -> Team:
    return Team(
        team_id=team_id,
        season=2026,
        abbr=abbr,
        name=f"Club {abbr}",
        league="AL",
        division="AL East",
    )


def _make_game(
    game_pk: int,
    *,
    date: str,
    home_id: int = 147,
    away_id: int = 110,
    home_runs: int = 6,
    away_runs: int = 2,
    home_hits: int = 10,
    away_hits: int = 5,
    home_errors: int = 0,
    away_errors: int = 2,
    status: str = "final",
) -> Game:
    return Game(
        game_pk=game_pk,
        season=2026,
        date=date,
        completion_date=date if status == "final" else None,
        game_datetime=f"{date}T23:05:00Z",
        start_time_tbd=False,
        game_number=1,
        game_type="R",
        series_description="Regular Season",
        venue_id=3313,
        home_team_id=home_id,
        away_team_id=away_id,
        status=status,
        home_runs=home_runs if status == "final" else None,
        away_runs=away_runs if status == "final" else None,
        home_hits=home_hits if status == "final" else None,
        away_hits=away_hits if status == "final" else None,
        home_errors=home_errors if status == "final" else None,
        away_errors=away_errors if status == "final" else None,
        innings=9 if status == "final" else None,
        home_starter_id=None,
        away_starter_id=None,
    )


def _make_box(game_pk: int, **overrides: int | None) -> GameBoxscore:
    kwargs: dict[str, int | None] = {
        "game_pk": game_pk,
        "season": 2026,
        "home_sp_id": 1001,
        "away_sp_id": 2001,
    }
    kwargs.update(overrides)
    for f in GameBoxscore.__dataclass_fields__:
        if f not in kwargs:
            kwargs[f] = 0
    return GameBoxscore(**kwargs)  # type: ignore[arg-type]


def test_compute_strength_ratings_mean_half_ordering_and_no_starter_ids() -> None:
    seen_ctxs: list[dict[str, Any] | None] = []

    class _LinearPredictor(Predictor):
        model_version = "stub-linear"

        def __init__(self) -> None:
            self.skill = {1: 0.30, 2: 0.10, 3: 0.0, 4: -0.40}

        def fit(self, games, prior=None) -> None:
            pass

        def predict_game(self, home_id: int, away_id: int, ctx: dict[str, Any] | None = None) -> float:
            seen_ctxs.append(ctx)
            # Include asymmetric HFA (+0.04) to verify balanced home/away round-robin still averages 0.500 exactly.
            p = 0.5 + 0.04 + (self.skill[home_id] - self.skill[away_id]) * 0.5
            return min(max(p, 0.01), 0.99)

        def get_team_metrics(self) -> dict[int, dict[str, float]]:
            return {}

    ratings = compute_strength_ratings([1, 2, 3, 4], _LinearPredictor(), season=2026, as_of_date="2026-07-01")
    assert set(ratings.keys()) == {1, 2, 3, 4}
    # 4 * 3 = 12 ordered pairs evaluated, never passing individual starter IDs.
    assert len(seen_ctxs) == 12
    assert all(c is not None and "home_starter_id" not in c and "away_starter_id" not in c for c in seen_ctxs)
    assert all(c is not None and c["season"] == 2026 and c["date"] == "2026-07-01" for c in seen_ctxs)

    # Exact mathematical invariant: mean strength rating across all clubs == 0.500000
    assert math.isclose(sum(ratings.values()) / len(ratings), 0.5, abs_tol=1e-12)
    # Strict monotonic ordering matching underlying skill
    assert ratings[1] > ratings[2] > ratings[3] > ratings[4]


def test_derive_team_stats_preseason_nulls_exact_formulas_and_zero_lookahead() -> None:
    teams = [_make_team(147, "NYY"), _make_team(110, "BAL")]
    games = [
        _make_game(1, date="2026-04-01", home_id=147, away_id=110, home_runs=6, away_runs=2),
        # Future game on as_of_date must NOT leak into team_stats!
        _make_game(2, date="2026-04-02", home_id=110, away_id=147, home_runs=15, away_runs=0),
    ]
    boxes = {
        1: _make_box(
            1,
            # NYY batting: 30 AB, 10 H (6 1B, 2 2B, 0 3B, 2 HR), 4 BB (1 IBB -> 3 uBB), 1 HBP, 1 SF
            home_bat_ab=30, home_bat_h=10, home_bat_2b=2, home_bat_3b=0, home_bat_hr=2,
            home_bat_bb=4, home_bat_ibb=1, home_bat_hbp=1, home_bat_sf=1,
            home_fld_errors=1,
            # NYY pitching: SP (18 outs, 24 BF, 8 SO, 2 BB, 0 HBP, 1 HR) + BP (9 outs, 11 BF, 4 SO, 1 BB, 1 HBP, 0 HR)
            home_sp_outs=18, home_sp_bf=24, home_sp_so=8, home_sp_bb=2, home_sp_hbp=0, home_sp_hr=1,
            home_bp_outs=9, home_bp_bf=11, home_bp_so=4, home_bp_bb=1, home_bp_hbp=1, home_bp_hr=0,
            # BAL batting & pitching
            away_bat_ab=32, away_bat_h=5, away_bat_2b=1, away_bat_3b=0, away_bat_hr=1,
            away_bat_bb=3, away_bat_ibb=0, away_bat_hbp=1, away_bat_sf=0,
            away_fld_errors=2,
            away_sp_outs=15, away_sp_bf=22, away_sp_so=3, away_sp_bb=3, away_sp_hbp=1, away_sp_hr=2,
            away_bp_outs=9, away_bp_bf=14, away_bp_so=2, away_bp_bb=1, away_bp_hbp=0, away_bp_hr=0,
        ),
        2: _make_box(2, home_bat_ab=40, home_bat_h=20, away_bat_ab=30, away_bat_h=0),
    }

    # 1. Preseason (2026-03-30): 0 games completed -> all rate fields must be None!
    p_pre = partition_games_as_of(games, "2026-03-30")
    stats_pre = derive_team_stats(teams, p_pre, boxscores=boxes)
    for tid in (147, 110):
        s = stats_pre[tid]
        assert s.games_played == 0
        assert s.win_pct is None
        assert s.runs_per_game is None
        assert s.runs_allowed_per_game is None
        assert s.run_diff_per_game is None
        assert s.hits_per_game is None
        assert s.errors_per_game is None
        assert s.woba is None
        assert s.pitch_fip is None
        assert s.pitch_k_bb_pct is None

    # 2. Regular season (2026-04-02): strictly game 1 included (game 2 on 2026-04-02 excluded!)
    p_apr2 = partition_games_as_of(games, "2026-04-02")
    stats_apr2 = derive_team_stats(teams, p_apr2, boxscores=boxes)
    nyy = stats_apr2[147]
    assert nyy.games_played == 1
    assert nyy.win_pct == 1.0
    assert nyy.runs_per_game == 6.0
    assert nyy.runs_allowed_per_game == 2.0
    assert nyy.run_diff_per_game == 4.0
    assert nyy.hits_per_game == 10.0
    assert nyy.errors_per_game == 1.0

    # Exact wOBA: (0.69*3 + 0.72*1 + 0.89*6 + 1.27*2 + 2.10*2) / (30 + 3 + 1 + 1)
    expected_woba = (0.69 * 3 + 0.72 * 1 + 0.89 * 6 + 1.27 * 2 + 2.10 * 2) / 35.0
    assert nyy.woba is not None and math.isclose(nyy.woba, expected_woba, rel_tol=1e-9)

    # Exact Pitching K-BB%: (12 SO - 3 BB) / 35 BF
    expected_kbb = (12 - 3) / 35.0
    assert nyy.pitch_k_bb_pct is not None and math.isclose(nyy.pitch_k_bb_pct, expected_kbb, rel_tol=1e-9)

    # Exact Pitching FIP: (13*1 + 3*(3 + 1) - 2*12) / (27/3) + 3.10
    expected_fip = (13.0 * 1 + 3.0 * 4 - 2.0 * 12) / 9.0 + FIP_CONSTANT
    assert nyy.pitch_fip is not None and math.isclose(nyy.pitch_fip, expected_fip, rel_tol=1e-9)


def test_validator_rejects_bad_strength_mean_and_non_null_preseason_stats() -> None:
    import copy, json
    from pathlib import Path

    sample = json.loads((Path(__file__).resolve().parent / "fixtures" / "sample_standings.json").read_text())
    # Baseline passes
    validate_serialized_standings_conservation(sample)

    # Bad mean strength_rating rejected
    bad_sr = copy.deepcopy(sample)
    bad_sr["teams"][0]["strength_rating"] = 0.75
    with pytest.raises(PublishValidationError, match="mean strength_rating"):
        validate_serialized_standings_conservation(bad_sr)

    # Non-null stat on 0-game team rejected
    bad_pre = copy.deepcopy(sample)
    bad_pre["teams"][0]["wins"] = 0
    bad_pre["teams"][0]["losses"] = 0
    bad_pre["teams"][0]["remaining_games"] = 162
    bad_pre["teams"][0]["proj_wins"] = 81.0
    bad_pre["teams"][0]["proj_losses"] = 81.0
    bad_pre["teams"][0]["team_stats"]["games_played"] = 0
    bad_pre["teams"][0]["team_stats"]["woba"] = 0.320
    with pytest.raises(PublishValidationError, match="must be null when games_played == 0"):
        validate_serialized_standings_conservation(bad_pre)
