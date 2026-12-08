"""Fast side-by-side prediction scoring & model comparison CLI.

Evaluates registered MLB predictors out-of-sample on archived seasons using
strict day-by-day walk-forward evaluation, reporting:
  - Log Loss (primary proper scoring rule) & paired bootstrap 95% CI vs reference
  - Brier Score & Brier Skill Score (BSS) vs the home-field null baseline
  - Accuracy, Expected Calibration Error (ECE), mean predicted vs actual home win rate
  - Optional per-season matrix, season-stage breakdown (Early / Mid / Late),
    10-bin reliability table, and OOF Parquet export for rapid ensemble stacking

Usage:
    python -m pipeline.model.benchmark
    python -m pipeline.model.benchmark --exclude-2020 --by-season --by-stage --calibration
    python -m pipeline.model.benchmark --eval-seasons 2026 --compare-to elo-v1
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pipeline.ingest.boxscores import GameBoxscore, load_archived_boxscores
from pipeline.ingest.normalize import Game, load_archived_season
from pipeline.model.backtest import (
    BacktestReport,
    CalibrationBin,
    GamePrediction,
    PairedDelta,
    compute_brier_score,
    compute_brier_skill_score,
    compute_calibration,
    compute_log_loss,
    evaluate_walk_forward_predictions,
    paired_bootstrap_delta,
    save_oof_predictions,
)
from pipeline.model.base import Predictor
from pipeline.model.registry import get_predictor_factory, list_registered_models
from pipeline.storage import LocalStorage, Storage, archive_boxscores_key


@dataclass(frozen=True)
class ModelBenchmarkResult:
    """Complete out-of-sample benchmark output for one registered model."""

    name: str
    report: BacktestReport
    predictions: list[GamePrediction]
    ece: float
    calibration_bins: list[CalibrationBin]
    elapsed_seconds: float


def discover_archived_seasons(storage_dir: Path) -> list[int]:
    """Return sorted season years available under `<storage_dir>/archive/games_*.parquet`."""
    archive_dir = storage_dir / "archive"
    if not archive_dir.is_dir():
        return []
    seasons: list[int] = []
    for p in archive_dir.glob("games_*.parquet"):
        match = re.fullmatch(r"games_(\d{4})\.parquet", p.name)
        if match:
            seasons.append(int(match.group(1)))
    return sorted(seasons)


def load_optional_boxscores(seasons: Sequence[int], storage: Storage) -> dict[int, GameBoxscore]:
    """Load archived boxscores for all requested seasons that exist in `storage`."""
    merged: dict[int, GameBoxscore] = {}
    for y in seasons:
        if storage.exists(archive_boxscores_key(y)):
            merged.update(load_archived_boxscores(y, storage))
    return merged


def _season_stage(iso_date: str) -> str:
    month = int(iso_date[5:7])
    if month <= 5:
        return "Early (Mar-May)"
    if month <= 7:
        return "Mid (Jun-Jul)"
    return "Late (Aug-Oct)"


def run_benchmark(
    model_names: Sequence[str],
    games: Sequence[Game],
    *,
    eval_seasons: Sequence[int],
    factory_overrides: dict[str, Callable[[], Predictor]] | None = None,
    boxscores: dict[int, GameBoxscore] | None = None,
) -> list[ModelBenchmarkResult]:
    """Evaluate each model on identical games and eval_seasons, returning ranked results."""
    results: list[ModelBenchmarkResult] = []
    for name in model_names:
        factory = (
            factory_overrides[name]
            if (factory_overrides and name in factory_overrides)
            else get_predictor_factory(name)
        )
        t0 = time.perf_counter()
        report, preds = evaluate_walk_forward_predictions(
            factory,
            games,
            eval_seasons=eval_seasons,
            boxscores=boxscores,
        )
        elapsed = time.perf_counter() - t0
        probs = [p.home_win_prob for p in preds]
        outcomes = [p.home_won for p in preds]
        ece, bins = compute_calibration(probs, outcomes, n_bins=10)
        results.append(
            ModelBenchmarkResult(
                name=name,
                report=report,
                predictions=preds,
                ece=ece,
                calibration_bins=bins,
                elapsed_seconds=elapsed,
            )
        )

    results.sort(key=lambda r: r.report.log_loss)
    return results


def format_leaderboard(
    results: Sequence[ModelBenchmarkResult],
    *,
    compare_to: str | None = None,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
) -> str:
    """Format a compact side-by-side comparison leaderboard."""
    if not results:
        return "No models evaluated."

    by_name = {r.name: r for r in results}
    home_ref = by_name.get("baseline-home")
    comp_ref = by_name.get(compare_to) if compare_to else home_ref
    if comp_ref is None:
        comp_ref = results[-1]

    sample = results[0].report
    lines = [
        f"Burn-in seasons: {list(sample.burn_in_seasons)}",
        f"Eval seasons:    {list(sample.eval_seasons)} ({sample.n_games:,} games, actual home win {sample.home_win_rate:.3%})",
        f"Reference model: {comp_ref.name}",
        "",
        (
            f"{'Model':<18} {'LogLoss':>9} {'dLL vs ref (95% CI)':>26} "
            f"{'Brier':>9} {'BSS':>8} {'Acc':>7} {'ECE':>7} {'PredH':>7} {'Time':>6}"
        ),
        "-" * 106,
    ]

    for res in results:
        r = res.report
        bss_str = (
            f"{compute_brier_skill_score(r.brier_score, home_ref.report.brier_score) * 100:+7.2f}%"
            if home_ref is not None
            else f"{'n/a':>8}"
        )
        if res.name == comp_ref.name:
            delta_str = f"{'(ref)':>26}"
        else:
            delta: PairedDelta = paired_bootstrap_delta(
                res.predictions,
                comp_ref.predictions,
                n_resamples=bootstrap_resamples,
                seed=seed,
            )
            delta_str = (
                f"{delta.log_loss_delta:+.5f} [{delta.log_loss_ci_low:+.5f},{delta.log_loss_ci_high:+.5f}]"
            )
        lines.append(
            f"{res.name:<18} {r.log_loss:>9.5f} {delta_str:>26} "
            f"{r.brier_score:>9.5f} {bss_str:>8} {r.accuracy * 100:>6.2f}% "
            f"{res.ece:>7.4f} {r.mean_pred_home_prob:>7.3f} {res.elapsed_seconds:>5.2f}s"
        )

    lines.append("-" * 106)
    lines.append("Lower LogLoss / Brier / ECE is better; positive BSS (%) beats baseline-home.")
    return "\n".join(lines)


def format_by_season(results: Sequence[ModelBenchmarkResult]) -> str:
    """Format a per-season Log Loss comparison table across all evaluated models."""
    if not results:
        return ""
    seasons = list(results[0].report.eval_seasons)
    header = f"{'Season':<8} {'Games':>6} " + " ".join(f"{r.name:>14}" for r in results)
    lines = ["", "Per-Season Log Loss (lower is better):", header, "-" * len(header)]
    for season in seasons:
        n_games = results[0].report.by_season[season].n_games
        vals = " ".join(f"{r.report.by_season[season].log_loss:>14.5f}" for r in results)
        lines.append(f"{season:<8} {n_games:>6d} {vals}")
    return "\n".join(lines)


def format_by_stage(results: Sequence[ModelBenchmarkResult]) -> str:
    """Format Early / Mid / Late season Log Loss breakdown across models."""
    if not results:
        return ""
    stages = ("Early (Mar-May)", "Mid (Jun-Jul)", "Late (Aug-Oct)")
    header = f"{'Stage':<18} {'Games':>6} " + " ".join(f"{r.name:>14}" for r in results)
    lines = ["", "Season-Stage Log Loss (lower is better):", header, "-" * len(header)]

    grouped_by_model: dict[str, dict[str, tuple[list[float], list[float]]]] = {}
    for res in results:
        stage_map: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
        for p in res.predictions:
            st = _season_stage(p.completion_date)
            stage_map[st][0].append(p.home_win_prob)
            stage_map[st][1].append(p.home_won)
        grouped_by_model[res.name] = stage_map

    for st in stages:
        ref_probs, _ = grouped_by_model[results[0].name].get(st, ([], []))
        if not ref_probs:
            continue
        vals = []
        for res in results:
            sp, sy = grouped_by_model[res.name].get(st, ([], []))
            vals.append(f"{compute_log_loss(sp, sy):>14.5f}" if sp else f"{'n/a':>14}")
        lines.append(f"{st:<18} {len(ref_probs):>6d} " + " ".join(vals))
    return "\n".join(lines)


def format_calibration_tables(results: Sequence[ModelBenchmarkResult]) -> str:
    """Format 10-bin reliability tables for each evaluated model."""
    lines: list[str] = []
    for res in results:
        lines.append("")
        lines.append(f"Calibration ({res.name}, ECE={res.ece:.4f}):")
        lines.append(f"  {'Bin':<12} {'Games':>6} {'MeanPred':>9} {'Actual':>9} {'Gap':>9}")
        for b in res.calibration_bins:
            gap = b.mean_actual - b.mean_pred
            lines.append(
                f"  [{b.lower:.1f}, {b.upper:.1f})  {b.count:>6d} "
                f"{b.mean_pred:>9.4f} {b.mean_actual:>9.4f} {gap:>+9.4f}"
            )
    return "\n".join(lines)


def main(
    argv: list[str] | None = None,
    *,
    storage: Storage | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Fast out-of-sample prediction scoring and model comparison bench."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list_registered_models(),
        help=f"Registered models to compare (default: {' '.join(list_registered_models())}).",
    )
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=None,
        help="Archived seasons to load (default: auto-discover all archive/games_*.parquet).",
    )
    parser.add_argument(
        "--eval-seasons",
        type=int,
        nargs="+",
        default=None,
        help="Seasons to evaluate out-of-sample (default: all loaded except first burn-in and 2026 holdout).",
    )
    parser.add_argument(
        "--include-holdout",
        action="store_true",
        help="Include the final archived season (e.g. 2026 holdout) in default --eval-seasons.",
    )
    parser.add_argument(
        "--exclude-2020",
        action="store_true",
        help="Exclude the 60-game 2020 COVID season from evaluated seasons (still retained in history).",
    )
    parser.add_argument(
        "--compare-to",
        type=str,
        default="baseline-home",
        help="Reference model name for paired bootstrap LogLoss deltas (default: baseline-home).",
    )
    parser.add_argument(
        "--by-season",
        action="store_true",
        help="Print per-season Log Loss breakdown table.",
    )
    parser.add_argument(
        "--by-stage",
        action="store_true",
        help="Print Early/Mid/Late season Log Loss breakdown.",
    )
    parser.add_argument(
        "--calibration",
        action="store_true",
        help="Print 10-bin reliability/calibration tables.",
    )
    parser.add_argument(
        "--save-oof-dir",
        type=Path,
        default=None,
        help="Optional directory to write <model>.parquet OOF predictions for ensemble stacking.",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=Path(os.environ.get("MLB_STORAGE_DIR", "data")),
        help="Root directory for LocalStorage archives (default: ./data).",
    )
    args = parser.parse_args(argv)

    active_storage = storage if storage is not None else LocalStorage(args.storage_dir)
    seasons = (
        sorted(set(args.seasons))
        if args.seasons is not None
        else discover_archived_seasons(args.storage_dir)
    )
    if len(seasons) < 2:
        raise ValueError(
            f"Need at least 2 archived seasons (burn-in + eval) in {args.storage_dir}/archive/; found {seasons}"
        )

    if args.eval_seasons is not None:
        eval_seasons = sorted(set(args.eval_seasons))
    else:
        # Default: first season is burn-in, last season (2026) is held out unless --include-holdout.
        if len(seasons) >= 3 and not args.include_holdout:
            eval_seasons = seasons[1:-1]
        else:
            eval_seasons = seasons[1:]

    if args.exclude_2020:
        eval_seasons = [y for y in eval_seasons if y != 2020]
    if not eval_seasons:
        raise ValueError("No evaluation seasons remaining after filters.")

    all_games: list[Game] = []
    for y in seasons:
        all_games.extend(load_archived_season(y, active_storage))
    boxscores = load_optional_boxscores(seasons, active_storage) or None

    results = run_benchmark(
        args.models,
        all_games,
        eval_seasons=eval_seasons,
        boxscores=boxscores,
    )

    if args.save_oof_dir is not None:
        for res in results:
            save_oof_predictions(args.save_oof_dir / f"{res.name}.parquet", res.predictions)

    print(format_leaderboard(results, compare_to=args.compare_to))
    if args.by_season:
        print(format_by_season(results))
    if args.by_stage:
        print(format_by_stage(results))
    if args.calibration:
        print(format_calibration_tables(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
