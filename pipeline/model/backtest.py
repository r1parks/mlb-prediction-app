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

from pipeline.ingest.normalize import Game, load_archived_season
from pipeline.model.base import Predictor
from pipeline.model.elo import BasicEloPredictor
from pipeline.storage import LocalStorage, Storage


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


def compute_brier_score(probs: Sequence[float], outcomes: Sequence[float]) -> float:
    """Compute mean squared probability error (lower is better; 0.25 = coin flip)."""
    if not probs or len(probs) != len(outcomes):
        raise ValueError("probs and outcomes must be non-empty sequences of equal length")
    return sum((p - y) ** 2 for p, y in zip(probs, outcomes)) / len(probs)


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


def _is_eval_regular_game(game: Game) -> bool:
    return (
        game.game_type == "R"
        and game.status == "final"
        and game.completion_date is not None
        and game.home_team_id is not None
        and game.away_team_id is not None
        and game.home_runs is not None
        and game.away_runs is not None
        and game.home_runs != game.away_runs
    )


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


def evaluate_walk_forward(
    predictor_factory: Callable[[], Predictor],
    games: Sequence[Game],
    *,
    eval_seasons: Iterable[int],
    use_incremental: bool = True,
) -> BacktestReport:
    """Run strict day-by-day out-of-sample walk-forward evaluation on regular-season games.

    All completed regular-season games in seasons earlier than `min(eval_seasons)`
    serve as burn-in. Within each evaluated season, games are grouped by
    `completion_date`: every game on date D is predicted BEFORE the model sees
    any game outcome from date D (zero lookahead leakage).

    Works with any `Predictor` implementation; uses `partial_fit` when available
    and `use_incremental=True`, otherwise refits cleanly from `history`.
    """
    eval_season_tuple = tuple(sorted(set(eval_seasons)))
    if not eval_season_tuple:
        raise ValueError("eval_seasons must contain at least one season")

    eval_set = set(eval_season_tuple)
    max_eval_season = max(eval_season_tuple)

    qualifying = [
        g for g in games if _is_eval_regular_game(g) and g.season <= max_eval_season
    ]
    qualifying.sort(
        key=lambda g: (
            g.season,
            g.completion_date or g.date,
            g.date,
            g.game_datetime,
            g.game_number,
            g.game_pk,
        )
    )

    by_season_games: dict[int, list[Game]] = defaultdict(list)
    for g in qualifying:
        by_season_games[g.season].append(g)

    missing_eval = [y for y in eval_season_tuple if not by_season_games.get(y)]
    if missing_eval:
        raise ValueError(f"No completed regular-season games found for eval seasons: {missing_eval}")

    all_seasons = sorted(by_season_games.keys())
    burn_in_seasons = tuple(y for y in all_seasons if y < eval_season_tuple[0])

    predictor = predictor_factory()
    can_incremental = use_incremental and callable(getattr(predictor, "partial_fit", None))

    history: list[Game] = []
    for y in burn_in_seasons:
        history.extend(by_season_games[y])

    if can_incremental:
        predictor.fit(history)

    all_probs: list[float] = []
    all_outcomes: list[float] = []
    by_season_metrics: dict[int, SeasonBacktestMetrics] = {}

    for season in all_seasons:
        if season < eval_season_tuple[0]:
            continue

        season_games = by_season_games[season]
        if season not in eval_set:
            if can_incremental:
                predictor.partial_fit(season_games)  # type: ignore[attr-defined]
            history.extend(season_games)
            continue

        # Advance winter regression into `season` before predicting Opening Day!
        if can_incremental:
            predictor.partial_fit([], target_season=season)  # type: ignore[attr-defined]

        dates_in_season: dict[str, list[Game]] = defaultdict(list)
        for g in season_games:
            assert g.completion_date is not None
            dates_in_season[g.completion_date].append(g)

        season_probs: list[float] = []
        season_outcomes: list[float] = []

        for comp_date in sorted(dates_in_season.keys()):
            day_games = dates_in_season[comp_date]
            if not can_incremental:
                predictor.fit(history, prior={"target_season": season})

            for g in day_games:
                assert g.home_team_id is not None and g.away_team_id is not None
                assert g.home_runs is not None and g.away_runs is not None
                prob = predictor.predict_game(
                    g.home_team_id,
                    g.away_team_id,
                    ctx={"date": g.date, "season": g.season, "game_pk": g.game_pk},
                )
                if not (0.0 < prob < 1.0) or not math.isfinite(prob):
                    raise ValueError(
                        f"Predictor {predictor.model_version!r} emitted invalid probability "
                        f"{prob!r} for game {g.game_pk}"
                    )
                outcome = 1.0 if g.home_runs > g.away_runs else 0.0
                season_probs.append(prob)
                season_outcomes.append(outcome)

            if can_incremental:
                predictor.partial_fit(day_games)  # type: ignore[attr-defined]
            history.extend(day_games)

        by_season_metrics[season] = _summarize_season(season, season_probs, season_outcomes)
        all_probs.extend(season_probs)
        all_outcomes.extend(season_outcomes)

    total_n = len(all_probs)
    total_correct = sum(int((p >= 0.5) == (y >= 0.5)) for p, y in zip(all_probs, all_outcomes))

    return BacktestReport(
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
