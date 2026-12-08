"""Model-agnostic walk-forward backtest harness.

Evaluates any `Predictor` out-of-sample on completed regular-season games day by
day (strictly predicting all games on date D before updating with date D's
outcomes) and reports Brier score, log loss, accuracy, and calibration.

Usage:
    python -m pipeline.model.backtest --storage-dir data --seasons 2021 2022 2023 2024 2025 2026 --eval-seasons 2026
    python -m pipeline.model.backtest --storage-dir data --seasons 2021 2022 2023 2024 2025 2026 --eval-seasons 2022 2023 2024 2025 2026
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.games import chronological_key, game_winner_loser, is_completed_regular_game
from pipeline.ingest.normalize import Game, load_archived_season
from pipeline.model.base import IncrementalPredictor, Predictor
from pipeline.model.elo import BasicEloPredictor
from pipeline.storage import LocalStorage, Storage


@dataclass(frozen=True)
class GamePrediction:
    """One strict out-of-sample walk-forward prediction for a completed regular-season game."""

    game_pk: int
    season: int
    completion_date: str
    date: str
    home_team_id: int
    away_team_id: int
    home_win_prob: float
    home_won: float


@dataclass(frozen=True)
class CalibrationBin:
    """Reliability bin summarizing predicted probability vs. empirical home win rate."""

    lower: float
    upper: float
    count: int
    mean_pred: float
    mean_actual: float


@dataclass(frozen=True)
class PairedDelta:
    """Paired bootstrap comparison of a candidate model against a reference model.

    Negative deltas for `log_loss_delta` and `brier_delta` indicate the candidate
    improves upon (has lower loss than) the reference model.
    """

    n_games: int
    log_loss_delta: float
    log_loss_ci_low: float
    log_loss_ci_high: float
    log_loss_p_better: float
    brier_delta: float
    brier_ci_low: float
    brier_ci_high: float
    brier_p_better: float


@dataclass(frozen=True)
class SeasonBacktestMetrics:
    """Out-of-sample walk-forward metrics for one MLB season."""

    season: int
    n_games: int
    brier_score: float
    log_loss: float
    accuracy: float
    home_win_rate: float
    mean_pred_home_prob: float


@dataclass(frozen=True)
class BacktestReport:
    """Aggregate and per-season walk-forward backtest metrics."""

    model_version: str
    burn_in_seasons: tuple[int, ...]
    eval_seasons: tuple[int, ...]
    n_games: int
    brier_score: float
    log_loss: float
    accuracy: float
    home_win_rate: float
    mean_pred_home_prob: float
    by_season: dict[int, SeasonBacktestMetrics]


OOF_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("game_pk", pa.int64(), nullable=False),
        pa.field("season", pa.int32(), nullable=False),
        pa.field("completion_date", pa.string(), nullable=False),
        pa.field("date", pa.string(), nullable=False),
        pa.field("home_team_id", pa.int64(), nullable=False),
        pa.field("away_team_id", pa.int64(), nullable=False),
        pa.field("home_win_prob", pa.float64(), nullable=False),
        pa.field("home_won", pa.float64(), nullable=False),
    ]
)


def compute_brier_score(probs: Sequence[float], outcomes: Sequence[float]) -> float:
    """Compute mean squared probability error (lower is better; 0.25 = coin flip)."""
    if not probs or len(probs) != len(outcomes):
        raise ValueError("probs and outcomes must be non-empty sequences of equal length")
    return sum((p - y) ** 2 for p, y in zip(probs, outcomes)) / len(probs)


def compute_brier_skill_score(brier_score: float, reference_brier: float) -> float:
    """Compute Brier Skill Score `1 - brier / ref_brier` (higher is better; 0 = reference)."""
    if reference_brier <= 0.0:
        raise ValueError("reference_brier must be strictly positive")
    return 1.0 - (brier_score / reference_brier)


def compute_log_loss(
    probs: Sequence[float],
    outcomes: Sequence[float],
    *,
    eps: float = 1e-12,
) -> float:
    """Compute binary cross-entropy log loss in nats (lower is better; ln(2) ~= 0.6931)."""
    if not probs or len(probs) != len(outcomes):
        raise ValueError("probs and outcomes must be non-empty sequences of equal length")
    total = 0.0
    for p, y in zip(probs, outcomes):
        clipped = min(max(p, eps), 1.0 - eps)
        total += -(y * math.log(clipped) + (1.0 - y) * math.log(1.0 - clipped))
    return total / len(probs)


def compute_calibration(
    probs: Sequence[float],
    outcomes: Sequence[float],
    *,
    n_bins: int = 10,
) -> tuple[float, list[CalibrationBin]]:
    """Compute Expected Calibration Error (ECE) and equal-width reliability bins."""
    if not probs or len(probs) != len(outcomes):
        raise ValueError("probs and outcomes must be non-empty sequences of equal length")
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")

    p_arr = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(outcomes, dtype=np.float64)
    n_total = len(p_arr)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[CalibrationBin] = []
    ece = 0.0

    for idx in range(n_bins):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        if idx == n_bins - 1:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        mean_pred = float(np.mean(p_arr[mask]))
        mean_actual = float(np.mean(y_arr[mask]))
        ece += (count / n_total) * abs(mean_pred - mean_actual)
        bins.append(
            CalibrationBin(
                lower=lo,
                upper=hi,
                count=count,
                mean_pred=mean_pred,
                mean_actual=mean_actual,
            )
        )

    return float(ece), bins


def paired_bootstrap_delta(
    candidate: Sequence[GamePrediction],
    reference: Sequence[GamePrediction],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    eps: float = 1e-12,
) -> PairedDelta:
    """Compute paired game-level bootstrap CIs for candidate minus reference loss.

    Aligns predictions strictly by `game_pk` so comparisons are always paired on
    the exact same games. Negative deltas mean `candidate` outperforms `reference`.
    """
    ref_by_pk = {p.game_pk: p for p in reference}
    cand_probs: list[float] = []
    ref_probs: list[float] = []
    outcomes: list[float] = []

    for c in candidate:
        r = ref_by_pk.get(c.game_pk)
        if r is None:
            continue
        cand_probs.append(c.home_win_prob)
        ref_probs.append(r.home_win_prob)
        outcomes.append(c.home_won)

    n = len(outcomes)
    if n == 0:
        raise ValueError("No overlapping game_pks between candidate and reference predictions.")

    p_c = np.clip(np.asarray(cand_probs, dtype=np.float64), eps, 1.0 - eps)
    p_r = np.clip(np.asarray(ref_probs, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(outcomes, dtype=np.float64)

    ll_c = -(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c))
    ll_r = -(y * np.log(p_r) + (1.0 - y) * np.log(1.0 - p_r))
    br_c = (p_c - y) ** 2
    br_r = (p_r - y) ** 2

    ll_diff = ll_c - ll_r
    br_diff = br_c - br_r

    obs_ll_delta = float(np.mean(ll_diff))
    obs_br_delta = float(np.mean(br_diff))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_ll = np.mean(ll_diff[idx], axis=1)
    boot_br = np.mean(br_diff[idx], axis=1)

    return PairedDelta(
        n_games=n,
        log_loss_delta=obs_ll_delta,
        log_loss_ci_low=float(np.percentile(boot_ll, 2.5)),
        log_loss_ci_high=float(np.percentile(boot_ll, 97.5)),
        log_loss_p_better=float(np.mean(boot_ll < 0.0)),
        brier_delta=obs_br_delta,
        brier_ci_low=float(np.percentile(boot_br, 2.5)),
        brier_ci_high=float(np.percentile(boot_br, 97.5)),
        brier_p_better=float(np.mean(boot_br < 0.0)),
    )


def save_oof_predictions(path: Path, predictions: Sequence[GamePrediction]) -> None:
    """Persist out-of-sample walk-forward predictions to a compact Parquet file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pydict(
        {
            "game_pk": [p.game_pk for p in predictions],
            "season": [p.season for p in predictions],
            "completion_date": [p.completion_date for p in predictions],
            "date": [p.date for p in predictions],
            "home_team_id": [p.home_team_id for p in predictions],
            "away_team_id": [p.away_team_id for p in predictions],
            "home_win_prob": [p.home_win_prob for p in predictions],
            "home_won": [p.home_won for p in predictions],
        },
        schema=OOF_PARQUET_SCHEMA,
    )
    pq.write_table(table, path, compression="zstd")


def load_oof_predictions(path: Path) -> list[GamePrediction]:
    """Load cached out-of-sample walk-forward predictions from Parquet."""
    table = pq.read_table(path)
    rows = table.to_pylist()
    return [
        GamePrediction(
            game_pk=int(r["game_pk"]),
            season=int(r["season"]),
            completion_date=str(r["completion_date"]),
            date=str(r["date"]),
            home_team_id=int(r["home_team_id"]),
            away_team_id=int(r["away_team_id"]),
            home_win_prob=float(r["home_win_prob"]),
            home_won=float(r["home_won"]),
        )
        for r in rows
    ]


def _summarize_season(
    season: int,
    probs: Sequence[float],
    outcomes: Sequence[float],
) -> SeasonBacktestMetrics:
    n = len(probs)
    correct = sum(int((p >= 0.5) == (y >= 0.5)) for p, y in zip(probs, outcomes))
    return SeasonBacktestMetrics(
        season=season,
        n_games=n,
        brier_score=compute_brier_score(probs, outcomes),
        log_loss=compute_log_loss(probs, outcomes),
        accuracy=correct / n,
        home_win_rate=sum(outcomes) / n,
        mean_pred_home_prob=sum(probs) / n,
    )


def evaluate_walk_forward_predictions(
    predictor_factory: Callable[[], Predictor],
    games: Sequence[Game],
    *,
    eval_seasons: Iterable[int],
    use_incremental: bool = True,
    boxscores: dict[int, object] | None = None,
) -> tuple[BacktestReport, list[GamePrediction]]:
    """Run strict day-by-day out-of-sample walk-forward evaluation and return per-game predictions.

    All completed regular-season games in seasons earlier than `min(eval_seasons)`
    serve as burn-in. Within each evaluated season, games are grouped by
    `completion_date`: every game on date D is predicted BEFORE the model sees
    any game outcome from date D (zero lookahead leakage).
    """
    eval_season_tuple = tuple(sorted(set(eval_seasons)))
    if not eval_season_tuple:
        raise ValueError("eval_seasons must contain at least one season")

    eval_set = set(eval_season_tuple)
    max_eval_season = max(eval_season_tuple)

    qualifying = [
        g for g in games if g.season <= max_eval_season and is_completed_regular_game(g)
    ]
    qualifying.sort(key=chronological_key)

    by_season_games: dict[int, list[Game]] = defaultdict(list)
    for g in qualifying:
        by_season_games[g.season].append(g)

    missing_eval = [y for y in eval_season_tuple if not by_season_games.get(y)]
    if missing_eval:
        raise ValueError(f"No completed regular-season games found for eval seasons: {missing_eval}")

    all_seasons = sorted(by_season_games.keys())
    burn_in_seasons = tuple(y for y in all_seasons if y < eval_season_tuple[0])

    predictor = predictor_factory()
    if boxscores is not None:
        set_box_fn = getattr(predictor, "set_boxscores", None)
        if callable(set_box_fn):
            set_box_fn(boxscores)
    incremental_predictor: IncrementalPredictor | None = (
        predictor if (use_incremental and isinstance(predictor, IncrementalPredictor)) else None
    )

    history: list[Game] = []
    for y in burn_in_seasons:
        history.extend(by_season_games[y])

    if incremental_predictor is not None:
        incremental_predictor.fit(history)

    all_probs: list[float] = []
    all_outcomes: list[float] = []
    all_predictions: list[GamePrediction] = []
    by_season_metrics: dict[int, SeasonBacktestMetrics] = {}

    for season in all_seasons:
        if season < eval_season_tuple[0]:
            continue

        season_games = by_season_games[season]
        if season not in eval_set:
            if incremental_predictor is not None:
                incremental_predictor.partial_fit(season_games)
            history.extend(season_games)
            continue

        # Advance winter regression / season reset into `season` before predicting Opening Day.
        if incremental_predictor is not None:
            incremental_predictor.partial_fit([], target_season=season)

        dates_in_season: dict[str, list[Game]] = defaultdict(list)
        for g in season_games:
            assert g.completion_date is not None
            dates_in_season[g.completion_date].append(g)

        season_probs: list[float] = []
        season_outcomes: list[float] = []

        for comp_date in sorted(dates_in_season.keys()):
            day_games = dates_in_season[comp_date]
            if incremental_predictor is None:
                predictor.fit(history, prior={"target_season": season, "as_of_date": comp_date})

            for g in day_games:
                winner_id, _ = game_winner_loser(g)
                assert g.home_team_id is not None and g.away_team_id is not None
                assert g.completion_date is not None
                prob = predictor.predict_game(
                    g.home_team_id,
                    g.away_team_id,
                    ctx={
                        "date": g.date,
                        "season": g.season,
                        "game_pk": g.game_pk,
                        "game_datetime": g.game_datetime,
                        "game_number": g.game_number,
                        "venue_id": g.venue_id,
                        "home_starter_id": g.home_starter_id,
                        "away_starter_id": g.away_starter_id,
                    },
                )
                if not (0.0 < prob < 1.0) or not math.isfinite(prob):
                    raise ValueError(
                        f"Predictor {predictor.model_version!r} emitted invalid probability "
                        f"{prob!r} for game {g.game_pk}"
                    )
                outcome = 1.0 if winner_id == g.home_team_id else 0.0
                season_probs.append(prob)
                season_outcomes.append(outcome)
                all_predictions.append(
                    GamePrediction(
                        game_pk=g.game_pk,
                        season=g.season,
                        completion_date=g.completion_date,
                        date=g.date,
                        home_team_id=g.home_team_id,
                        away_team_id=g.away_team_id,
                        home_win_prob=prob,
                        home_won=outcome,
                    )
                )

            if incremental_predictor is not None:
                incremental_predictor.partial_fit(day_games)
            history.extend(day_games)

        by_season_metrics[season] = _summarize_season(season, season_probs, season_outcomes)
        all_probs.extend(season_probs)
        all_outcomes.extend(season_outcomes)

    total_n = len(all_probs)
    total_correct = sum(int((p >= 0.5) == (y >= 0.5)) for p, y in zip(all_probs, all_outcomes))

    report = BacktestReport(
        model_version=predictor.model_version,
        burn_in_seasons=burn_in_seasons,
        eval_seasons=eval_season_tuple,
        n_games=total_n,
        brier_score=compute_brier_score(all_probs, all_outcomes),
        log_loss=compute_log_loss(all_probs, all_outcomes),
        accuracy=total_correct / total_n,
        home_win_rate=sum(all_outcomes) / total_n,
        mean_pred_home_prob=sum(all_probs) / total_n,
        by_season=by_season_metrics,
    )
    return report, all_predictions


def evaluate_walk_forward(
    predictor_factory: Callable[[], Predictor],
    games: Sequence[Game],
    *,
    eval_seasons: Iterable[int],
    use_incremental: bool = True,
) -> BacktestReport:
    """Run strict day-by-day out-of-sample walk-forward evaluation on regular-season games."""
    report, _ = evaluate_walk_forward_predictions(
        predictor_factory,
        games,
        eval_seasons=eval_seasons,
        use_incremental=use_incremental,
    )
    return report


def format_backtest_report(report: BacktestReport) -> str:
    """Format a human-readable summary table of walk-forward backtest results."""
    lines = [
        f"Model: {report.model_version}",
        f"Burn-in seasons: {list(report.burn_in_seasons)}",
        f"Eval seasons:    {list(report.eval_seasons)}",
        "",
        f"{'Season':<8} {'Games':>6} {'Brier':>9} {'LogLoss':>9} {'Acc':>7} {'HomeWin':>8} {'PredHome':>9}",
        "-" * 62,
    ]
    for season in report.eval_seasons:
        m = report.by_season[season]
        lines.append(
            f"{season:<8} {m.n_games:>6d} {m.brier_score:>9.5f} {m.log_loss:>9.5f} "
            f"{m.accuracy:>7.3f} {m.home_win_rate:>8.3f} {m.mean_pred_home_prob:>9.3f}"
        )
    lines.append("-" * 62)
    lines.append(
        f"{'TOTAL':<8} {report.n_games:>6d} {report.brier_score:>9.5f} {report.log_loss:>9.5f} "
        f"{report.accuracy:>7.3f} {report.home_win_rate:>8.3f} {report.mean_pred_home_prob:>9.3f}"
    )
    return "\n".join(lines)


def main(
    argv: list[str] | None = None,
    *,
    storage: Storage | None = None,
    predictor_factory: Callable[[], Predictor] = BasicEloPredictor,
) -> int:
    parser = argparse.ArgumentParser(description="Walk-forward backtest harness for MLB predictors.")
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=[2021, 2022, 2023, 2024, 2025, 2026],
        help="Archived seasons to load (burn-in + eval). Default: 2021..2026.",
    )
    parser.add_argument(
        "--eval-seasons",
        type=int,
        nargs="+",
        default=[2022, 2023, 2024, 2025, 2026],
        help="Subset of seasons to evaluate out-of-sample. Default: 2022..2026.",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=Path(os.environ.get("MLB_STORAGE_DIR", "data")),
        help="Root directory for LocalStorage archives (default: ./data).",
    )
    args = parser.parse_args(argv)

    active_storage = storage if storage is not None else LocalStorage(args.storage_dir)
    all_games: list[Game] = []
    for season in sorted(set(args.seasons)):
        all_games.extend(load_archived_season(season, active_storage))

    report = evaluate_walk_forward(
        predictor_factory,
        all_games,
        eval_seasons=args.eval_seasons,
    )
    print(format_backtest_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
