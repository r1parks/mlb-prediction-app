"""Unit tests for EnsemblePredictor, logit/linear stackers, and LOSO evaluation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pipeline.ingest.normalize import Game
from pipeline.model.backtest import GamePrediction, evaluate_walk_forward_predictions
from pipeline.model.baselines import HomeFieldBaseline, WinRateLog5Baseline
from pipeline.model.elo import BasicEloPredictor
from pipeline.model.ensemble import (
    EnsembleConfig,
    EnsemblePredictor,
    evaluate_ensemble_loso,
    fit_linear_stacker,
    fit_logit_stacker,
    predict_stacked,
)
from pipeline.model.mov_elo import MovEloPredictor
from pipeline.model.srs import SrsPredictor


def _make_game(
    game_pk: int,
    *,
    season: int,
    date: str,
    home_id: int,
    away_id: int,
    home_runs: int,
    away_runs: int,
) -> Game:
    return Game(
        game_pk=game_pk,
        season=season,
        date=date,
        completion_date=date,
        game_datetime=f"{date}T23:05:00Z",
        start_time_tbd=False,
        game_number=1,
        game_type="R",
        series_description="Regular Season",
        venue_id=3313,
        home_team_id=home_id,
        away_team_id=away_id,
        status="final",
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


def test_logit_and_linear_stackers_recover_stronger_signal_and_keep_bounds() -> None:
    rng = np.random.default_rng(123)
    n = 1000
    # Model 1 is informative; Model 2 is pure noise around 0.5.
    true_z = rng.normal(0.15, 0.7, size=n)
    true_p = 1.0 / (1.0 + np.exp(-true_z))
    y = (rng.random(n) < true_p).astype(np.float64)

    p1 = np.clip(true_p, 0.05, 0.95)
    p2 = np.clip(0.5 + rng.normal(0.0, 0.15, size=n), 0.05, 0.95)
    P = np.column_stack([p1, p2])

    w_logit, b_logit = fit_logit_stacker(P, y, l2=1.0, non_negative=True)
    assert w_logit[0] > 0.7
    assert w_logit[1] < 0.15
    assert np.all(w_logit >= 0.0)
    stacked_logit = predict_stacked(P, w_logit, b_logit, method="logit")
    assert np.all((stacked_logit > 0.0) & (stacked_logit < 1.0))

    w_lin, b_lin = fit_linear_stacker(P, y, l2=1.0, non_negative=True)
    assert w_lin[0] > 0.7
    assert w_lin[1] < 0.15
    assert np.all(w_lin >= 0.0)
    stacked_lin = predict_stacked(P, w_lin, b_lin, method="linear")
    assert np.all((stacked_lin > 0.0) & (stacked_lin < 1.0))


def test_ensemble_predictor_config_roundtrip_neutral_symmetry_and_incremental_fit(tmp_path: Path) -> None:
    cfg = EnsembleConfig(
        model_version="ensemble-test-v1",
        method="logit",
        member_names=("srs", "elo-mov"),
        weights=(0.6, 0.4),
        intercept=0.05,
    )
    cfg_path = tmp_path / "ensemble.json"
    cfg.save_json(cfg_path)
    reloaded = EnsembleConfig.load_json(cfg_path)
    assert reloaded == cfg

    ens = EnsemblePredictor.from_config(reloaded)
    games = [
        _make_game(1, season=2024, date="2024-04-01", home_id=147, away_id=110, home_runs=6, away_runs=2),
        _make_game(2, season=2024, date="2024-04-02", home_id=110, away_id=147, home_runs=1, away_runs=5),
        _make_game(3, season=2024, date="2024-04-03", home_id=147, away_id=119, home_runs=4, away_runs=1),
    ]
    ens.fit(games[:2])
    ens.partial_fit(games[2:])

    p_home = ens.predict_game(147, 110)
    assert 0.5 < p_home < 1.0

    # Neutral site must preserve exact symmetry P(A vs B) + P(B vs A) == 1.0 for both logit and linear!
    p_n1 = ens.predict_game(147, 110, ctx={"neutral_site": True})
    p_n2 = ens.predict_game(110, 147, ctx={"neutral_site": True})
    assert math.isclose(p_n1 + p_n2, 1.0, rel_tol=1e-9)

    ens_lin = EnsemblePredictor(
        [("srs", SrsPredictor(), 0.6), ("elo-mov", MovEloPredictor(), 0.4)],
        intercept=0.02,
        method="linear",
    )
    ens_lin.fit(games)
    p_l1 = ens_lin.predict_game(147, 110, ctx={"neutral_site": True})
    p_l2 = ens_lin.predict_game(110, 147, ctx={"neutral_site": True})
    assert math.isclose(p_l1 + p_l2, 1.0, rel_tol=1e-9)

    # Metrics combine prefixed sub-model diagnostics cleanly.
    metrics = ens.get_team_metrics()
    assert "srs__srs" in metrics[147]
    assert "elo_mov__elo_mov" in metrics[147]

    # Lookahead guard propagates from members.
    with pytest.raises(ValueError, match="Lookahead leakage"):
        ens.partial_fit(
            [_make_game(99, season=2024, date="2024-04-10", home_id=147, away_id=110, home_runs=3, away_runs=1)],
            as_of_date="2024-04-10",
        )


def test_evaluate_ensemble_loso_works_across_multiple_seasons() -> None:
    games: list[Game] = []
    pk = 1
    for season in (2022, 2023, 2024):
        for day in range(1, 21):
            d = f"{season}-05-{day:02d}"
            games.append(_make_game(pk, season=season, date=d, home_id=147, away_id=110, home_runs=6, away_runs=2))
            pk += 1
            games.append(
                _make_game(
                    pk,
                    season=season,
                    date=d,
                    home_id=110,
                    away_id=147,
                    home_runs=2 if day % 3 else 5,
                    away_runs=5 if day % 3 else 2,
                )
            )
            pk += 1

    oof: dict[str, list[GamePrediction]] = {}
    for name, factory in [
        ("baseline-home", HomeFieldBaseline),
        ("baseline-log5", WinRateLog5Baseline),
        ("elo-v1", BasicEloPredictor),
        ("elo-mov", MovEloPredictor),
        ("srs", SrsPredictor),
    ]:
        _, preds = evaluate_walk_forward_predictions(factory, games, eval_seasons=[2023, 2024])
        oof[name] = preds

    res_logit = evaluate_ensemble_loso(oof, ["srs", "elo-mov", "baseline-log5"], method="logit")
    res_linear = evaluate_ensemble_loso(oof, ["srs", "elo-mov", "baseline-log5"], method="linear")

    assert len(res_logit.loso_predictions) == 80
    assert len(res_linear.loso_predictions) == 80
    assert all(w >= 0.0 for w in res_logit.full_weights)
    assert all(w >= 0.0 for w in res_linear.full_weights)
    assert 0.0 < res_logit.log_loss < 1.0
    assert 0.0 < res_linear.log_loss < 1.0
