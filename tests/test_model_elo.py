"""Unit and walk-forward backtest tests for pipeline.model (Step 4)."""

from __future__ import annotations

import gzip
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from pipeline.ingest.normalize import Game, games_to_parquet_bytes, load_archived_season
from pipeline.model.backtest import (
    compute_brier_score,
    compute_log_loss,
    evaluate_walk_forward,
    format_backtest_report,
    main as backtest_main,
)
from pipeline.model.base import IncrementalPredictor, Predictor
from pipeline.model.elo import BasicEloPredictor, EloParams, load_elo_params
from pipeline.storage import LocalStorage, archive_games_key

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
ARCHIVE_DIR = REPO_ROOT / "data"


def _load_2024_fixture_games() -> list[Game]:
    raw_bytes = gzip.decompress((FIXTURES_DIR / "games_2024.json.gz").read_bytes())
    return [Game(**row) for row in json.loads(raw_bytes)]


def _make_game(
    game_pk: int,
    *,
    season: int = 2025,
    game_date: str = "2025-04-01",
    completion_date: str | None = None,
    home_team_id: int = 147,
    away_team_id: int = 110,
    home_runs: int = 5,
    away_runs: int = 3,
    game_type: str = "R",
    status: str = "final",
) -> Game:
    comp = completion_date if completion_date is not None else game_date
    return Game(
        game_pk=game_pk,
        season=season,
        date=game_date,
        completion_date=comp if status == "final" else None,
        game_datetime=f"{game_date}T23:05:00Z",
        start_time_tbd=False,
        game_number=1,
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


def test_predictor_abcs_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        Predictor()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        IncrementalPredictor()  # type: ignore[abstract]
    assert isinstance(BasicEloPredictor(), IncrementalPredictor)


def test_load_elo_params_and_validation() -> None:
    params = load_elo_params()
    assert params.model_version == "elo-v1"
    assert params.initial_rating == 1500.0
    assert params.k_factor > 0
    assert 0.0 <= params.offseason_regression <= 1.0
    assert 0.0 < params.prob_epsilon < 0.5

    with pytest.raises(ValueError, match="k_factor"):
        EloParams("bad", 1500.0, 0.0, 24.0, 0.33)
    with pytest.raises(ValueError, match="offseason_regression"):
        EloParams("bad", 1500.0, 4.0, 24.0, 1.5)
    with pytest.raises(ValueError, match="prob_epsilon"):
        EloParams("bad", 1500.0, 4.0, 24.0, 0.33, prob_epsilon=0.0)


def test_elo_probabilities_hfa_neutral_site_and_strict_bounds() -> None:
    params = EloParams("elo-test", 1500.0, 6.0, 24.0, 0.333333, prob_epsilon=1e-6)
    elo = BasicEloPredictor(params)

    p_home = elo.predict_game(147, 110)
    expected_hfa = 1.0 / (1.0 + 10.0 ** (-24.0 / 400.0))
    assert math.isclose(p_home, expected_hfa, rel_tol=1e-12)
    assert math.isclose(elo.predict_game(147, 110, ctx={"neutral_site": True}), 0.5, abs_tol=1e-12)

    elo.fit([], prior={"ratings": {147: 25000.0, 110: -25000.0}})
    assert elo.predict_game(147, 110) == pytest.approx(1.0 - 1e-6)
    assert elo.predict_game(110, 147) == pytest.approx(1e-6)
    assert 0.0 < elo.predict_game(147, 110) < 1.0
    assert 0.0 < elo.predict_game(110, 147) < 1.0


def test_elo_trains_only_on_regular_season_chronologically_and_conserves_mean() -> None:
    params = EloParams("elo-test", 1500.0, 10.0, 24.0, 0.25)
    games = [
        _make_game(1, season=2025, game_date="2025-04-01", home_team_id=147, away_team_id=110, home_runs=5, away_runs=2),
        _make_game(2, season=2025, game_date="2025-04-02", home_team_id=110, away_team_id=119, home_runs=2, away_runs=6),
        _make_game(3, season=2025, game_date="2025-10-25", home_team_id=147, away_team_id=119, home_runs=10, away_runs=0, game_type="W"),
        _make_game(4, season=2025, game_date="2025-09-29", home_team_id=147, away_team_id=110, status="cancelled"),
        _make_game(5, season=2025, game_date="2025-04-03", home_team_id=147, away_team_id=110, status="scheduled"),
    ]

    elo_ordered = BasicEloPredictor(params)
    elo_ordered.fit(games)

    elo_shuffled = BasicEloPredictor(params)
    elo_shuffled.fit(list(reversed(games)))

    assert elo_ordered.get_team_metrics() == elo_shuffled.get_team_metrics()

    metrics = elo_ordered.get_team_metrics()
    assert set(metrics.keys()) == {110, 119, 147}
    assert sum(m["elo"] for m in metrics.values()) == pytest.approx(3 * 1500.0, abs=1e-9)

    elo_reg_only = BasicEloPredictor(params)
    elo_reg_only.fit(games[:2])
    assert elo_ordered.get_team_metrics() == elo_reg_only.get_team_metrics()


def test_elo_lookahead_guard_idempotent_partial_fit_and_tie_policy() -> None:
    params = EloParams("elo-test", 1500.0, 10.0, 0.0, 0.25)
    g1 = _make_game(1, season=2025, game_date="2025-04-01", home_team_id=147, away_team_id=110, home_runs=5, away_runs=2)
    g2 = _make_game(2, season=2025, game_date="2025-04-05", home_team_id=110, away_team_id=147, home_runs=4, away_runs=1)

    # Anti-lookahead guard rejects games completing on or after as_of_date.
    elo = BasicEloPredictor(params)
    with pytest.raises(ValueError, match="Lookahead violation"):
        elo.fit([g1, g2], prior={"as_of_date": "2025-04-05"})

    # Fitting with valid cutoff succeeds.
    elo.fit([g1], prior={"as_of_date": "2025-04-05"})
    rating_after_g1 = elo.get_rating(147)

    # Re-running partial_fit with an overlapping batch is idempotent (no double-counting).
    elo.partial_fit([g1], as_of_date="2025-04-05")
    assert elo.get_rating(147) == pytest.approx(rating_after_g1, abs=1e-12)

    # Tied official final regular-season game raises ValueError consistently with state.py.
    tie_game = _make_game(3, season=2025, game_date="2025-04-06", home_runs=3, away_runs=3)
    with pytest.raises(ValueError, match="ended in a tie"):
        elo.partial_fit([tie_game])


def test_elo_offseason_regression_on_season_boundary_and_preseason_target() -> None:
    params = EloParams("elo-test", 1500.0, 20.0, 0.0, 0.25)

    g_2025 = _make_game(1, season=2025, game_date="2025-09-28", home_team_id=147, away_team_id=110, home_runs=5, away_runs=1)
    elo_2025 = BasicEloPredictor(params)
    elo_2025.fit([g_2025])
    assert elo_2025.get_rating(147) == pytest.approx(1510.0)
    assert elo_2025.get_rating(110) == pytest.approx(1490.0)

    elo_pre_2026 = BasicEloPredictor(params)
    elo_pre_2026.fit([g_2025], prior={"target_season": 2026, "team_ids": [147, 110, 119]})
    assert elo_pre_2026.get_rating(147) == pytest.approx(1507.5)
    assert elo_pre_2026.get_rating(110) == pytest.approx(1492.5)
    assert elo_pre_2026.get_rating(119) == pytest.approx(1500.0)

    g_2026 = _make_game(2, season=2026, game_date="2026-03-26", home_team_id=147, away_team_id=110, home_runs=4, away_runs=2)
    elo_with_2026 = BasicEloPredictor(params)
    elo_with_2026.fit([g_2025, g_2026], prior={"target_season": 2026})

    p_expected = 1.0 / (1.0 + 10.0 ** (-(1507.5 - 1492.5) / 400.0))
    expected_147 = 1507.5 + 20.0 * (1.0 - p_expected)
    assert elo_with_2026.get_rating(147) == pytest.approx(expected_147, abs=1e-12)


def test_brier_and_log_loss_math() -> None:
    assert compute_brier_score([0.5, 0.5], [1.0, 0.0]) == pytest.approx(0.25)
    assert compute_log_loss([0.5, 0.5], [1.0, 0.0]) == pytest.approx(math.log(2.0))
    assert compute_brier_score([1.0, 0.0], [1.0, 0.0]) == pytest.approx(0.0)

    with pytest.raises(ValueError):
        compute_brier_score([], [])
    with pytest.raises(ValueError):
        compute_log_loss([0.5], [1.0, 0.0])


def test_walk_forward_incremental_matches_full_refit_and_handles_gap_season() -> None:
    games = [
        # 2022 eval season
        _make_game(1, season=2022, game_date="2022-04-01", home_team_id=147, away_team_id=110, home_runs=5, away_runs=1),
        # 2023 non-evaluated gap season (must train model without being scored!)
        _make_game(2, season=2023, game_date="2023-04-01", home_team_id=147, away_team_id=110, home_runs=8, away_runs=0),
        _make_game(3, season=2023, game_date="2023-04-02", home_team_id=147, away_team_id=110, home_runs=7, away_runs=1),
        # 2024 eval season (including a doubleheader on Apr 2)
        _make_game(4, season=2024, game_date="2024-04-01", home_team_id=147, away_team_id=110, home_runs=6, away_runs=3),
        _make_game(5, season=2024, game_date="2024-04-02", home_team_id=110, away_team_id=147, home_runs=4, away_runs=2),
        _make_game(6, season=2024, game_date="2024-04-02", home_team_id=110, away_team_id=147, home_runs=1, away_runs=5),
    ]

    rep_inc = evaluate_walk_forward(BasicEloPredictor, games, eval_seasons=[2022, 2024], use_incremental=True)
    rep_full = evaluate_walk_forward(BasicEloPredictor, games, eval_seasons=[2022, 2024], use_incremental=False)

    assert rep_inc.eval_seasons == (2022, 2024)
    assert set(rep_inc.by_season.keys()) == {2022, 2024}
    assert rep_inc.n_games == 4  # 1 game in 2022 + 3 games in 2024; 2023 trained but unscored
    assert rep_inc.brier_score == pytest.approx(rep_full.brier_score, abs=1e-12)
    assert rep_inc.log_loss == pytest.approx(rep_full.log_loss, abs=1e-12)

    class _ConstantPredictor(Predictor):
        model_version = "const-0.55"

        def fit(self, games: Sequence[Game], prior: dict[str, Any] | None = None) -> None:
            self._n = len(games)

        def predict_game(self, home_id: int, away_id: int, ctx: dict[str, Any] | None = None) -> float:
            return 0.55

        def get_team_metrics(self) -> dict[int, dict[str, float]]:
            return {}

    rep_const = evaluate_walk_forward(_ConstantPredictor, games, eval_seasons=[2024])
    assert rep_const.model_version == "const-0.55"
    assert rep_const.mean_pred_home_prob == pytest.approx(0.55)

    class _BadPredictor(_ConstantPredictor):
        def predict_game(self, home_id: int, away_id: int, ctx: dict[str, Any] | None = None) -> float:
            return 1.0

    with pytest.raises(ValueError, match="invalid probability"):
        evaluate_walk_forward(_BadPredictor, games, eval_seasons=[2024])


def test_backtest_cli_offline_with_injected_local_storage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    storage = LocalStorage(tmp_path)
    storage.write_bytes(
        archive_games_key(2024),
        games_to_parquet_bytes(
            [_make_game(1, season=2024, game_date="2024-04-01", home_team_id=147, away_team_id=110)]
        ),
    )
    storage.write_bytes(
        archive_games_key(2025),
        games_to_parquet_bytes(
            [_make_game(2, season=2025, game_date="2025-04-01", home_team_id=147, away_team_id=110)]
        ),
    )

    rc = backtest_main(
        ["--seasons", "2024", "2025", "--eval-seasons", "2025"],
        storage=storage,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Model: elo-v1" in out
    assert "2025" in out
    assert "TOTAL" in out


def test_elo_v1_offline_2024_full_season_benchmark() -> None:
    """Always-on offline full-season walk-forward benchmark using committed 2024 fixture."""
    games_2024 = _load_2024_fixture_games()

    elo = BasicEloPredictor()
    elo.fit(games_2024)
    metrics = elo.get_team_metrics()
    assert len(metrics) == 30
    assert sum(m["elo"] for m in metrics.values()) == pytest.approx(30 * 1500.0, abs=1e-6)

    rep1 = evaluate_walk_forward(BasicEloPredictor, games_2024, eval_seasons=[2024])
    rep2 = evaluate_walk_forward(BasicEloPredictor, games_2024, eval_seasons=[2024])
    assert rep1 == rep2
    assert rep1.n_games == 2429
    assert rep1.brier_score < 0.25
    assert rep1.log_loss < math.log(2.0)
    assert "elo-v1" in format_backtest_report(rep1)


def test_elo_v1_archived_2021_to_2026_burn_in_and_backtest_benchmark() -> None:
    storage = LocalStorage(ARCHIVE_DIR)
    required = list(range(2021, 2027))
    if not all(storage.exists(archive_games_key(y)) for y in required):
        pytest.skip("Run `python -m pipeline.run_daily --archive-season 2021 2022 2023 2024 2025 2026` first")

    all_games: list[Game] = []
    for y in required:
        all_games.extend(load_archived_season(y, storage))

    elo = BasicEloPredictor()
    elo.fit(all_games)
    metrics = elo.get_team_metrics()
    assert len(metrics) == 30
    assert sum(m["elo"] for m in metrics.values()) == pytest.approx(30 * 1500.0, abs=1e-6)

    rep1 = evaluate_walk_forward(BasicEloPredictor, all_games, eval_seasons=[2026])
    rep2 = evaluate_walk_forward(BasicEloPredictor, all_games, eval_seasons=[2026])
    assert rep1 == rep2
    assert rep1.burn_in_seasons == (2021, 2022, 2023, 2024, 2025)
    assert rep1.n_games == 2429
    assert rep1.brier_score < 0.25
    assert rep1.log_loss < math.log(2.0)
