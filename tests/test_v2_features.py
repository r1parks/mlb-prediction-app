"""Unit tests for Version 2 pipeline features: Strength Rating, TeamAggregateStats, resilience, and validators."""

from __future__ import annotations

import copy
import gzip
import json
import logging
import math
from pathlib import Path
from typing import Any

import pytest

from pipeline.export.validators import (
    PublishValidationError,
    validate_serialized_standings_conservation,
)
from pipeline.export.writer import build_standings_payload
from pipeline.ingest.base import MLBDataProvider
from pipeline.ingest.boxscores import GameBoxscore, sync_season_boxscores
from pipeline.ingest.normalize import Game, Team, normalize_teams
from pipeline.model.base import Predictor
from pipeline.model.elo import BasicEloPredictor
from pipeline.model.production import get_production_predictor
from pipeline.model.starter import StarterPitcherPredictor
from pipeline.model.strength import compute_strength_ratings
from pipeline.sim.regular_season import simulate_season
from pipeline.state import derive_standings, partition_games_as_of
from pipeline.storage import LocalStorage
from pipeline.team_stats import FIP_CONSTANT, derive_team_stats

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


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
    home_hits: int | None = 10,
    away_hits: int | None = 5,
    home_errors: int | None = 0,
    away_errors: int | None = 2,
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
            p = 0.5 + 0.04 + (self.skill[home_id] - self.skill[away_id]) * 0.5
            return min(max(p, 0.01), 0.99)

        def get_team_metrics(self) -> dict[int, dict[str, float]]:
            return {}

    ratings = compute_strength_ratings([1, 2, 3, 4], _LinearPredictor(), season=2026, as_of_date="2026-07-01")
    assert set(ratings.keys()) == {1, 2, 3, 4}
    assert len(seen_ctxs) == 12
    assert all(c is not None and "home_starter_id" not in c and "away_starter_id" not in c for c in seen_ctxs)
    assert all(c is not None and c["season"] == 2026 and c["date"] == "2026-07-01" for c in seen_ctxs)
    assert math.isclose(sum(ratings.values()) / len(ratings), 0.5, abs_tol=1e-12)
    assert ratings[1] > ratings[2] > ratings[3] > ratings[4]


def test_compute_strength_ratings_real_ensemble_v2_purity_and_rotation_average() -> None:
    raw_bytes = gzip.decompress((FIXTURES_DIR / "games_2024.json.gz").read_bytes())
    games_2024 = [Game(**row) for row in json.loads(raw_bytes)]
    teams_raw = json.loads((FIXTURES_DIR / "mlb_teams_2024.json").read_text(encoding="utf-8"))
    teams = normalize_teams(teams_raw, season=2024)
    team_ids = sorted(t.team_id for t in teams)

    partition = partition_games_as_of(games_2024, "2024-07-01")
    # Build minimal synthetic boxscores for first 60 completed games so all 4 members have live data.
    boxes = {
        g.game_pk: _make_box(
            g.game_pk,
            season=2024,
            home_bat_pa=38, home_bat_ab=34, home_bat_h=9, home_bat_2b=2, home_bat_hr=1, home_bat_bb=3, home_bat_so=7,
            away_bat_pa=36, away_bat_ab=33, away_bat_h=7, away_bat_2b=1, away_bat_hr=1, away_bat_bb=2, away_bat_so=9,
            home_sp_bf=24, home_sp_outs=18, home_sp_so=6, home_sp_bb=2, home_sp_hr=1, home_sp_air_outs=6, home_sp_ground_outs=6,
            home_bp_bf=12, home_bp_outs=9, home_bp_so=3, home_bp_bb=1, home_bp_hr=0, home_bp_air_outs=3,
            away_sp_bf=24, away_sp_outs=18, away_sp_so=5, away_sp_bb=2, away_sp_hr=1, away_sp_air_outs=6, away_sp_ground_outs=6,
            away_bp_bf=12, away_bp_outs=9, away_bp_so=2, away_bp_bb=1, away_bp_hr=1, away_bp_air_outs=4,
        )
        for g in partition.completed_regular[:60]
    }

    ens = get_production_predictor()
    ens.set_boxscores(boxes)
    ens.fit(partition.completed_regular, prior={"target_season": 2024, "as_of_date": "2024-07-01"})

    # Spy on StarterPitcherPredictor.predict_game to confirm zero starter IDs passed.
    sp_member = next(m for name, m, _ in ens._members if name == "starter-fip")
    assert isinstance(sp_member, StarterPitcherPredictor)
    seen_sp_ctxs: list[dict[str, Any] | None] = []
    orig_predict = sp_member.predict_game

    def _spy(home_id: int, away_id: int, ctx: dict[str, Any] | None = None) -> float:
        seen_sp_ctxs.append(ctx)
        return orig_predict(home_id, away_id, ctx=ctx)

    sp_member.predict_game = _spy  # type: ignore[method-assign]

    r1 = compute_strength_ratings(team_ids, ens, season=2024, as_of_date="2024-07-01")
    r2 = compute_strength_ratings(team_ids, ens, season=2024, as_of_date="2024-07-01")
    # Also verify cross-season call does not mutate internal state for subsequent 2024 calls!
    _ = compute_strength_ratings(team_ids, ens, season=2026, as_of_date="2026-07-01")
    r3 = compute_strength_ratings(team_ids, ens, season=2024, as_of_date="2024-07-01")

    assert len(r1) == 30
    assert math.isclose(sum(r1.values()) / 30.0, 0.5, abs_tol=1e-12)
    assert r1 == r2 == r3
    assert len(seen_sp_ctxs) == 4 * 30 * 29
    assert all(c is not None and "home_starter_id" not in c and "away_starter_id" not in c for c in seen_sp_ctxs)


def test_derive_team_stats_home_and_away_exact_formulas_and_zero_lookahead() -> None:
    teams = [_make_team(147, "NYY"), _make_team(110, "BAL")]
    games = [
        _make_game(1, date="2026-04-01", home_id=147, away_id=110, home_runs=6, away_runs=2),
        # Future game on as_of_date must NOT leak into team_stats!
        _make_game(2, date="2026-04-02", home_id=110, away_id=147, home_runs=15, away_runs=0),
    ]
    boxes = {
        1: _make_box(
            1,
            home_bat_ab=30, home_bat_h=10, home_bat_2b=2, home_bat_3b=0, home_bat_hr=2,
            home_bat_bb=4, home_bat_ibb=1, home_bat_hbp=1, home_bat_sf=1,
            home_fld_errors=1,
            home_sp_outs=18, home_sp_bf=24, home_sp_so=8, home_sp_bb=2, home_sp_hbp=0, home_sp_hr=1,
            home_bp_outs=9, home_bp_bf=11, home_bp_so=4, home_bp_bb=1, home_bp_hbp=1, home_bp_hr=0,
            away_bat_ab=32, away_bat_h=5, away_bat_2b=1, away_bat_3b=0, away_bat_hr=1,
            away_bat_bb=3, away_bat_ibb=0, away_bat_hbp=1, away_bat_sf=0,
            away_fld_errors=2,
            away_sp_outs=15, away_sp_bf=22, away_sp_so=3, away_sp_bb=3, away_sp_hbp=1, away_sp_hr=2,
            away_bp_outs=9, away_bp_bf=14, away_bp_so=2, away_bp_bb=1, away_bp_hbp=0, away_bp_hr=0,
        ),
        2: _make_box(2, home_bat_ab=40, home_bat_h=20, away_bat_ab=30, away_bat_h=0),
    }

    # Preseason: 0 games completed -> all rate fields None
    p_pre = partition_games_as_of(games, "2026-03-30")
    stats_pre = derive_team_stats(teams, p_pre, boxscores=boxes)
    for tid in (147, 110):
        s = stats_pre[tid]
        assert s.games_played == 0 and s.box_games == 0
        assert all(
            getattr(s, f) is None
            for f in (
                "win_pct", "runs_per_game", "runs_allowed_per_game", "run_diff_per_game",
                "hits_per_game", "errors_per_game", "woba", "pitch_fip", "pitch_k_bb_pct",
            )
        )

    # Regular season: strictly game 1 included (verify BOTH home NYY and away BAL exact values!)
    p_apr2 = partition_games_as_of(games, "2026-04-02")
    stats_apr2 = derive_team_stats(teams, p_apr2, boxscores=boxes)

    nyy = stats_apr2[147]
    assert nyy.games_played == 1 and nyy.box_games == 1
    assert nyy.win_pct == 1.0 and nyy.runs_per_game == 6.0 and nyy.runs_allowed_per_game == 2.0
    assert nyy.run_diff_per_game == 4.0 and nyy.hits_per_game == 10.0 and nyy.errors_per_game == 1.0
    expected_nyy_woba = (0.69 * 3 + 0.72 * 1 + 0.89 * 6 + 1.27 * 2 + 2.10 * 2) / 35.0
    assert nyy.woba is not None and math.isclose(nyy.woba, expected_nyy_woba, rel_tol=1e-9)
    assert nyy.pitch_k_bb_pct is not None and math.isclose(nyy.pitch_k_bb_pct, (12 - 3) / 35.0, rel_tol=1e-9)
    assert nyy.pitch_fip is not None and math.isclose(nyy.pitch_fip, (13.0 * 1 + 3.0 * 4 - 2.0 * 12) / 9.0 + FIP_CONSTANT, rel_tol=1e-9)

    bal = stats_apr2[110]
    assert bal.games_played == 1 and bal.box_games == 1
    assert bal.win_pct == 0.0 and bal.runs_per_game == 2.0 and bal.runs_allowed_per_game == 6.0
    assert bal.run_diff_per_game == -4.0 and bal.hits_per_game == 5.0 and bal.errors_per_game == 2.0
    # BAL batting: 32 AB, 5 H (3 1B, 1 2B, 1 HR), 3 uBB, 1 HBP, 0 SF -> den=36
    expected_bal_woba = (0.69 * 3 + 0.72 * 1 + 0.89 * 3 + 1.27 * 1 + 2.10 * 1) / 36.0
    assert bal.woba is not None and math.isclose(bal.woba, expected_bal_woba, rel_tol=1e-9)
    # BAL pitching: 24 outs (8 IP), 36 BF, 5 SO, 4 BB, 1 HBP, 2 HR
    assert bal.pitch_k_bb_pct is not None and math.isclose(bal.pitch_k_bb_pct, (5 - 4) / 36.0, rel_tol=1e-9)
    assert bal.pitch_fip is not None and math.isclose(bal.pitch_fip, (13.0 * 2 + 3.0 * 5 - 2.0 * 5) / 8.0 + FIP_CONSTANT, rel_tol=1e-9)


def test_derive_team_stats_linescore_fallback_partial_coverage_and_zero_denom_guards(
    caplog: pytest.LogCaptureFixture,
) -> None:
    teams = [_make_team(147, "NYY"), _make_team(110, "BAL")]
    games = [
        _make_game(1, date="2026-04-01", home_runs=5, away_runs=3, home_hits=9, away_hits=6, home_errors=1, away_errors=0),
        _make_game(2, date="2026-04-02", home_runs=4, away_runs=2, home_hits=7, away_hits=4, home_errors=0, away_errors=2),
    ]
    p = partition_games_as_of(games, "2026-04-05")

    # 1. No boxscores -> linescore fallback populates hits/errors; box rates are None
    stats_no_box = derive_team_stats(teams, p, boxscores={})
    assert stats_no_box[147].hits_per_game == 8.0
    assert stats_no_box[147].errors_per_game == 0.5
    assert stats_no_box[147].woba is None and stats_no_box[147].pitch_fip is None and stats_no_box[147].pitch_k_bb_pct is None

    # 2. Partial boxscore coverage (1 of 2 games = 50% < 95%) -> warns & nulls box rates to prevent skew
    partial_box = {
        1: _make_box(
            1,
            home_bat_ab=30, home_bat_h=9, home_fld_errors=1,
            home_sp_outs=18, home_sp_bf=24, home_sp_so=6, home_sp_bb=2, home_sp_hr=1,
            away_bat_ab=30, away_bat_h=6, away_fld_errors=0,
            away_sp_outs=18, away_sp_bf=24, away_sp_so=5, away_sp_bb=2, away_sp_hr=1,
        )
    }
    with caplog.at_level(logging.WARNING):
        stats_partial = derive_team_stats(teams, p, boxscores=partial_box)
    assert stats_partial[147].box_games == 1
    assert stats_partial[147].woba is None and stats_partial[147].pitch_fip is None and stats_partial[147].pitch_k_bb_pct is None
    assert "Partial boxscore coverage" in caplog.text

    # 3. Zero-denominator guards (ip == 0, bf == 0, woba_den == 0) do not raise ZeroDivisionError
    zero_boxes = {1: _make_box(1), 2: _make_box(2)}
    stats_zero = derive_team_stats(teams, p, boxscores=zero_boxes)
    assert stats_zero[147].woba is None and stats_zero[147].pitch_fip is None and stats_zero[147].pitch_k_bb_pct is None


def test_sync_season_boxscores_persists_partial_success_on_fetch_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class _FlakyProvider(MLBDataProvider):
        def fetch_teams(self, season: int) -> dict[str, Any]:
            return {"teams": []}

        def fetch_schedule(self, season: int, game_types=("R",)) -> dict[str, Any]:
            return {"dates": []}

        def fetch_standings(self, date: str, season: int | None = None) -> dict[str, Any]:
            return {"records": []}

        def fetch_boxscore(self, game_pk: int) -> dict[str, Any]:
            if game_pk == 202:
                raise TimeoutError("simulated timeout")
            return {
                "teams": {
                    "home": {"teamStats": {"batting": {}, "pitching": {}, "fielding": {}}, "pitchers": [], "players": {}},
                    "away": {"teamStats": {"batting": {}, "pitching": {}, "fielding": {}}, "pitchers": [], "players": {}},
                }
            }

    storage = LocalStorage(tmp_path)
    games = [_make_game(201, date="2026-04-01"), _make_game(202, date="2026-04-02"), _make_game(203, date="2026-04-03")]
    with caplog.at_level(logging.WARNING):
        merged, fetched = sync_season_boxscores(2026, games, _FlakyProvider(), storage, max_workers=2)
    assert fetched == 2
    assert set(merged.keys()) == {201, 203}
    assert "Failed to fetch 1/3 boxscore(s)" in caplog.text


def test_writer_and_validator_reject_missing_keys_and_invalid_v2_fields() -> None:
    sample = json.loads((FIXTURES_DIR / "sample_standings.json").read_text())
    validate_serialized_standings_conservation(sample)

    # 1. strength_rating outside (0, 1)
    bad_bounds = copy.deepcopy(sample)
    bad_bounds["teams"][0]["strength_rating"] = 1.0
    with pytest.raises(PublishValidationError, match="0.0 < sr < 1.0"):
        validate_serialized_standings_conservation(bad_bounds)

    # 2. Bad mean strength_rating
    bad_mean = copy.deepcopy(sample)
    bad_mean["teams"][0]["strength_rating"] = 0.75
    with pytest.raises(PublishValidationError, match="mean strength_rating"):
        validate_serialized_standings_conservation(bad_mean)

    # 3. games_played != wins + losses
    bad_gp = copy.deepcopy(sample)
    bad_gp["teams"][0]["team_stats"]["games_played"] += 1
    with pytest.raises(PublishValidationError, match="games_played"):
        validate_serialized_standings_conservation(bad_gp)

    # 4. Non-finite stat
    bad_nan = copy.deepcopy(sample)
    bad_nan["teams"][0]["team_stats"]["woba"] = float("nan")
    with pytest.raises(PublishValidationError, match="finite"):
        validate_serialized_standings_conservation(bad_nan)

    # 5. Null schedule-derived stat when games_played > 0
    bad_null_sched = copy.deepcopy(sample)
    bad_null_sched["teams"][0]["team_stats"]["runs_per_game"] = None
    with pytest.raises(PublishValidationError, match="must be non-null when games_played > 0"):
        validate_serialized_standings_conservation(bad_null_sched)

    # 6. Non-null stat on 0-game team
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

    # 7. Writer rejects missing team ID in strength_ratings or team_stats
    raw_bytes = gzip.decompress((FIXTURES_DIR / "games_2024.json.gz").read_bytes())
    games_2024 = [Game(**row) for row in json.loads(raw_bytes)]
    teams = normalize_teams(json.loads((FIXTURES_DIR / "mlb_teams_2024.json").read_text()), season=2024)
    part = partition_games_as_of(games_2024, "2024-07-01")
    standings = derive_standings(teams, part)
    elo = BasicEloPredictor()
    elo.fit(part.completed_regular, prior={"as_of_date": "2024-07-01"})
    sim = simulate_season(standings, part, elo, "regular_season", n_sims=100, seed=42)
    sr = compute_strength_ratings(sorted(standings.records.keys()), elo, season=2024, as_of_date="2024-07-01")
    ts = derive_team_stats(teams, part)

    sr_missing = dict(sr)
    sr_missing.pop(next(iter(sr_missing)))
    with pytest.raises(PublishValidationError, match="strength_ratings team IDs"):
        build_standings_payload(
            standings, sim, elo.get_team_metrics(),
            generated_at="2024-07-01T09:00:00Z", snapshot_origin="live", model_version="elo-v1",
            strength_ratings=sr_missing, team_stats=ts,
        )

    ts_missing = dict(ts)
    ts_missing.pop(next(iter(ts_missing)))
    with pytest.raises(PublishValidationError, match="team_stats team IDs"):
        build_standings_payload(
            standings, sim, elo.get_team_metrics(),
            generated_at="2024-07-01T09:00:00Z", snapshot_origin="live", model_version="elo-v1",
            strength_ratings=sr, team_stats=ts_missing,
        )
