"""Unit tests for naive baseline predictors and the walk-forward scoring/benchmark bench."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pipeline.ingest.normalize import Game
from pipeline.model.backtest import (
    GamePrediction,
    compute_brier_skill_score,
    compute_calibration,
    evaluate_walk_forward_predictions,
    load_oof_predictions,
    paired_bootstrap_delta,
    save_oof_predictions,
)
from pipeline.model.baselines import HomeFieldBaseline, WinRateLog5Baseline
from pipeline.model.benchmark import (
    discover_archived_seasons,
    format_by_season,
    format_by_stage,
    format_calibration_tables,
    format_leaderboard,
    run_benchmark,
)
from pipeline.model.registry import get_predictor_factory, list_registered_models


def _make_game(
    game_pk: int,
    *,
    season: int = 2024,
    date: str = "2024-04-01",
    home_id: int = 147,
    away_id: int = 110,
    home_runs: int = 5,
    away_runs: int = 3,
    game_type: str = "R",
    status: str = "final",
) -> Game:
    return Game(
        game_pk=game_pk,
        season=season,
        date=date,
        completion_date=date if status == "final" else None,
        game_datetime=f"{date}T23:05:00Z",
        start_time_tbd=False,
        game_number=1,
        game_type=game_type,
        series_description="Regular Season" if game_type == "R" else "World Series",
        venue_id=3313,
        home_team_id=home_id,
        away_team_id=away_id,
        status=status,
        home_runs=home_runs,
        away_runs=away_runs,
        home_hits=8,
        away_hits=6,
        home_errors=0,
        away_errors=1,
        innings=9,
        home_starter_id=None,
        away_starter_id=None,
    )


def test_home_field_baseline_prior_updates_idempotency_and_lookahead_guard() -> None:
    model = HomeFieldBaseline(prior_home_wins=5.3, prior_games=10.0)
    assert math.isclose(model.predict_game(147, 110), 0.53, rel_tol=1e-9)

    games = [
        _make_game(1, date="2024-04-01", home_runs=4, away_runs=2),  # home win
        _make_game(2, date="2024-04-02", home_runs=5, away_runs=1),  # home win
        _make_game(3, date="2024-04-03", home_runs=1, away_runs=3),  # away win
        _make_game(4, date="2024-10-25", home_runs=6, away_runs=0, game_type="W"),  # ignored
    ]
    model.fit(games, prior={"as_of_date": "2024-04-04"})
    expected = (2 + 5.3) / (3 + 10.0)
    assert math.isclose(model.predict_game(147, 110), expected, rel_tol=1e-9)
    assert math.isclose(model.predict_game(119, 144), expected, rel_tol=1e-9)

    # Idempotent partial_fit skips already-seen game_pks.
    model.partial_fit(games[:2])
    assert math.isclose(model.predict_game(147, 110), expected, rel_tol=1e-9)

    # Lookahead guard rejects games completed on or after as_of_date.
    with pytest.raises(ValueError, match="Lookahead leakage"):
        model.partial_fit(
            [_make_game(99, date="2024-04-10")],
            as_of_date="2024-04-10",
        )


def test_win_rate_log5_baseline_smoothing_exact_math_and_season_reset() -> None:
    model = WinRateLog5Baseline(alpha=1.0)

    # Zero games played: both teams have (0+1)/(0+0+2) = 0.5 -> Log5 = 0.5.
    assert math.isclose(model.smoothed_win_rate(147), 0.5, rel_tol=1e-9)
    assert math.isclose(model.predict_game(147, 110), 0.5, rel_tol=1e-9)

    # Team 147 goes 3-0 -> r = (3+1)/(3+2) = 4/5 = 0.80
    # Team 110 goes 0-3 -> r = (0+1)/(3+2) = 1/5 = 0.20
    # Team 119 goes 1-1 -> r = (1+1)/(2+2) = 2/4 = 0.50
    games_2024 = [
        _make_game(1, season=2024, date="2024-04-01", home_id=147, away_id=110, home_runs=5, away_runs=2),
        _make_game(2, season=2024, date="2024-04-02", home_id=147, away_id=110, home_runs=4, away_runs=1),
        _make_game(3, season=2024, date="2024-04-03", home_id=147, away_id=110, home_runs=6, away_runs=3),
        _make_game(4, season=2024, date="2024-04-04", home_id=119, away_id=121, home_runs=3, away_runs=1),
        _make_game(5, season=2024, date="2024-04-05", home_id=119, away_id=121, home_runs=1, away_runs=2),
    ]
    model.fit(games_2024)

    assert math.isclose(model.smoothed_win_rate(147), 0.8, rel_tol=1e-9)
    assert math.isclose(model.smoothed_win_rate(110), 0.2, rel_tol=1e-9)
    assert math.isclose(model.smoothed_win_rate(119), 0.5, rel_tol=1e-9)

    # Log5 vs a .500 team equals the team's own smoothed win rate (0.80).
    assert math.isclose(model.predict_game(147, 119, ctx={"season": 2024}), 0.8, rel_tol=1e-9)
    # Log5: 0.80 vs 0.20 -> (0.8 * 0.8) / (0.8 * 0.8 + 0.2 * 0.2) = 0.64 / 0.68 = 16/17
    assert math.isclose(model.predict_game(147, 110, ctx={"season": 2024}), 16 / 17, rel_tol=1e-9)
    # Symmetry: P(A vs B) + P(B vs A) == 1.0
    p_ab = model.predict_game(147, 110, ctx={"season": 2024})
    p_ba = model.predict_game(110, 147, ctx={"season": 2024})
    assert math.isclose(p_ab + p_ba, 1.0, rel_tol=1e-9)

    # Current-season only: predicting in 2025 before any 2025 games resets to 0.5.
    assert math.isclose(model.predict_game(147, 110, ctx={"season": 2025}), 0.5, rel_tol=1e-9)

    # Explicit season boundary via partial_fit([], target_season=2025) clears 2024 W-L.
    model.partial_fit([], target_season=2025)
    assert math.isclose(model.smoothed_win_rate(147), 0.5, rel_tol=1e-9)
    assert model.get_team_metrics()[147]["season_wins"] == 0.0

    # Idempotency + lookahead guard.
    model.partial_fit([_make_game(10, season=2025, date="2025-03-28", home_id=147, away_id=110, home_runs=3, away_runs=0)])
    model.partial_fit([_make_game(10, season=2025, date="2025-03-28", home_id=147, away_id=110, home_runs=3, away_runs=0)])
    assert model.get_team_metrics()[147]["season_wins"] == 1.0
    with pytest.raises(ValueError, match="Lookahead leakage"):
        model.partial_fit(
            [_make_game(11, season=2025, date="2025-03-29")],
            as_of_date="2025-03-29",
        )


def test_calibration_bss_paired_bootstrap_and_oof_roundtrip(tmp_path: Path) -> None:
    # Perfectly calibrated predictions have ECE == 0.
    ece_perfect, bins = compute_calibration([0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75], [1, 0, 0, 0, 1, 1, 1, 0])
    assert math.isclose(ece_perfect, 0.0, abs_tol=1e-12)
    assert len(bins) == 2

    assert math.isclose(compute_brier_skill_score(0.24, 0.25), 0.04, rel_tol=1e-9)

    # Paired bootstrap clearly detects a better model over a worse one.
    good: list[GamePrediction] = []
    bad: list[GamePrediction] = []
    for i in range(200):
        won = 1.0 if i % 2 == 0 else 0.0
        good.append(
            GamePrediction(
                game_pk=1000 + i,
                season=2024,
                completion_date="2024-06-01",
                date="2024-06-01",
                home_team_id=147,
                away_team_id=110,
                home_win_prob=0.70 if won == 1.0 else 0.30,
                home_won=won,
            )
        )
        bad.append(
            GamePrediction(
                game_pk=1000 + i,
                season=2024,
                completion_date="2024-06-01",
                date="2024-06-01",
                home_team_id=147,
                away_team_id=110,
                home_win_prob=0.50,
                home_won=won,
            )
        )

    delta = paired_bootstrap_delta(good, bad, n_resamples=300, seed=7)
    assert delta.n_games == 200
    assert delta.log_loss_delta < 0.0
    assert delta.log_loss_ci_high < 0.0
    assert delta.log_loss_p_better == 1.0
    assert delta.brier_delta < 0.0

    # OOF Parquet roundtrip preserves predictions exactly.
    oof_path = tmp_path / "good.parquet"
    save_oof_predictions(oof_path, good)
    loaded = load_oof_predictions(oof_path)
    assert loaded == good


def test_registry_and_benchmark_end_to_end_on_synthetic_seasons(tmp_path: Path) -> None:
    assert set(["baseline-home", "baseline-log5", "elo-v1"]).issubset(set(list_registered_models()))
    with pytest.raises(KeyError):
        get_predictor_factory("does-not-exist")

    games: list[Game] = []
    pk = 1
    for season in (2023, 2024):
        for day in range(1, 21):
            d = f"{season}-05-{day:02d}"
            # Stronger team 147 beats weaker team 110 consistently at home, splits on road.
            games.append(_make_game(pk, season=season, date=d, home_id=147, away_id=110, home_runs=5, away_runs=2))
            pk += 1
            games.append(
                _make_game(
                    pk,
                    season=season,
                    date=d,
                    home_id=110,
                    away_id=147,
                    home_runs=2 if day % 3 else 4,
                    away_runs=4 if day % 3 else 2,
                )
            )
            pk += 1

    results = run_benchmark(["baseline-home", "baseline-log5", "elo-v1"], games, eval_seasons=[2024])
    assert len(results) == 3
    # Leaderboard sorted ascending by log loss.
    assert results[0].report.log_loss <= results[1].report.log_loss <= results[2].report.log_loss

    board = format_leaderboard(results, compare_to="baseline-home", bootstrap_resamples=200)
    assert "baseline-home" in board
    assert "baseline-log5" in board
    assert "elo-v1" in board
    assert "Per-Season Log Loss" in format_by_season(results)
    assert "Season-Stage Log Loss" in format_by_stage(results)
    assert "Calibration (" in format_calibration_tables(results)

    # Also verify discover_archived_seasons picks up archive/games_YYYY.parquet only.
    arch_dir = tmp_path / "archive"
    arch_dir.mkdir()
    (arch_dir / "games_2018.parquet").write_bytes(b"")
    (arch_dir / "games_2020.parquet").write_bytes(b"")
    (arch_dir / "notes.txt").write_text("ignore")
    assert discover_archived_seasons(tmp_path) == [2018, 2020]

    # Verify evaluate_walk_forward_predictions matches game count.
    rep, preds = evaluate_walk_forward_predictions(WinRateLog5Baseline, games, eval_seasons=[2024])
    assert rep.n_games == len(preds) == 40


def test_mov_elo_margin_scaling_extra_innings_cap_and_guards() -> None:
    from pipeline.model.mov_elo import MovEloParams, MovEloPredictor

    m_close = MovEloPredictor(MovEloParams(k_factor=2.5, mov_exponent=0.6, margin_cap=10))
    m_blowout = MovEloPredictor(MovEloParams(k_factor=2.5, mov_exponent=0.6, margin_cap=10))
    m_extra = MovEloPredictor(MovEloParams(k_factor=2.5, mov_exponent=0.6, margin_cap=10, cap_extra_innings=True))

    g_close = _make_game(1, home_runs=4, away_runs=3)
    g_blowout = _make_game(2, home_runs=9, away_runs=2)
    g_extra = Game(**{**_make_game(3, home_runs=7, away_runs=4).__dict__, "innings": 11})

    m_close.fit([g_close])
    m_blowout.fit([g_blowout])
    m_extra.fit([g_extra])

    # Blowout produces a strictly larger Elo jump than a 1-run win.
    assert m_blowout.get_rating(147) > m_close.get_rating(147) > 1500.0
    # Zero-sum conservation around 1500.
    assert math.isclose(m_blowout.get_rating(147) + m_blowout.get_rating(110), 3000.0, rel_tol=1e-9)
    # Extra-inning 3-run win is capped to the exact same delta as a 1-run win.
    assert math.isclose(m_extra.get_rating(147), m_close.get_rating(147), rel_tol=1e-9)

    # Idempotent partial_fit + lookahead guard.
    before = m_blowout.get_rating(147)
    m_blowout.partial_fit([g_blowout])
    assert math.isclose(m_blowout.get_rating(147), before, rel_tol=1e-9)
    with pytest.raises(ValueError, match="Lookahead leakage"):
        m_blowout.partial_fit([_make_game(99, date="2024-04-05")], as_of_date="2024-04-05")
    # Neutral site removes HFA symmetrically.
    p_neutral = m_blowout.predict_game(147, 110, ctx={"neutral_site": True})
    p_neutral_rev = m_blowout.predict_game(110, 147, ctx={"neutral_site": True})
    assert math.isclose(p_neutral + p_neutral_rev, 1.0, rel_tol=1e-9)


def test_srs_predictor_sos_ordering_decay_idempotency_and_guards() -> None:
    from pipeline.model.srs import SrsParams, SrsPredictor

    srs = SrsPredictor(SrsParams(ridge_lambda=10.0, half_life_days=90.0, season_carry=0.5))

    # Zero games -> all ratings 0.0, neutral site predicts 0.5.
    assert srs.get_rating(147) == 0.0
    assert math.isclose(srs.predict_game(147, 110, ctx={"neutral_site": True}), 0.5, rel_tol=1e-9)

    # Team 147 dominates 110; team 110 dominates 119 -> rating(147) > rating(110) > rating(119).
    games = [
        _make_game(1, season=2024, date="2024-04-01", home_id=147, away_id=110, home_runs=7, away_runs=2),
        _make_game(2, season=2024, date="2024-04-02", home_id=110, away_id=147, home_runs=1, away_runs=6),
        _make_game(3, season=2024, date="2024-04-03", home_id=110, away_id=119, home_runs=8, away_runs=2),
        _make_game(4, season=2024, date="2024-04-04", home_id=119, away_id=110, home_runs=1, away_runs=5),
    ]
    srs.fit(games)

    assert srs.get_rating(147) > srs.get_rating(110) > srs.get_rating(119)
    assert srs.predict_game(147, 119) > srs.predict_game(147, 110) > 0.5

    # Neutral site symmetry.
    p1 = srs.predict_game(147, 119, ctx={"neutral_site": True})
    p2 = srs.predict_game(119, 147, ctx={"neutral_site": True})
    assert math.isclose(p1 + p2, 1.0, rel_tol=1e-9)

    # Offseason carry shrinks ratings smoothly toward 0.0.
    r_before = srs.get_rating(147)
    srs.partial_fit([], target_season=2025)
    assert 0.0 < srs.get_rating(147) < r_before

    # Idempotent partial_fit + lookahead guard.
    r_after_carry = srs.get_rating(147)
    srs.partial_fit([games[0]])
    assert math.isclose(srs.get_rating(147), r_after_carry, rel_tol=1e-9)
    with pytest.raises(ValueError, match="Lookahead leakage"):
        srs.partial_fit([_make_game(99, season=2025, date="2025-04-01")], as_of_date="2025-04-01")


