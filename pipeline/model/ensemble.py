"""Composable ensemble predictor framework and out-of-sample stacking CLI.

Supports combining any subset of `Predictor` implementations using either:
  - `logit` (recommended default): L2-regularized Logistic Regression in log-odds
    space (`sigmoid(intercept + sum(w_i * logit(p_i)))`), directly optimizing
    Log Loss and guaranteeing probabilities stay strictly inside (0, 1).
  - `linear`: Ridge linear combination of raw probabilities
    (`intercept + sum(w_i * p_i)`), clamped safely to (0, 1).

Both combiners support optional `non_negative=True` weights (default) to avoid
unstable positive/negative cancellation between correlated base models.

CLI Usage:
    python -m pipeline.model.ensemble --models srs elo-mov
    python -m pipeline.model.ensemble --models srs elo-mov elo-tuned baseline-log5 --all-subsets
    python -m pipeline.model.ensemble --models srs elo-mov --method linear
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from pipeline.ingest.normalize import Game, load_archived_season
from pipeline.model.backtest import (
    GamePrediction,
    compute_brier_score,
    compute_brier_skill_score,
    compute_calibration,
    compute_log_loss,
    evaluate_walk_forward_predictions,
    paired_bootstrap_delta,
)
from pipeline.model.base import IncrementalPredictor, Predictor
from pipeline.model.benchmark import discover_archived_seasons, load_optional_boxscores
from pipeline.model.registry import get_predictor_factory, list_registered_models
from pipeline.storage import LocalStorage, Storage

CombineMethod = Literal["logit", "linear"]
_CLIP_EPS = 1e-6


def _logit(p: float) -> float:
    clipped = min(max(float(p), _CLIP_EPS), 1.0 - _CLIP_EPS)
    return math.log(clipped / (1.0 - clipped))


def _sigmoid(z: float) -> float:
    clamped = min(max(float(z), -20.0), 20.0)
    return 1.0 / (1.0 + math.exp(-clamped))


def _logit_array(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, _CLIP_EPS, 1.0 - _CLIP_EPS)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid_array(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


@dataclass(frozen=True)
class EnsembleConfig:
    """Serializable configuration for an EnsemblePredictor."""

    model_version: str
    method: CombineMethod
    member_names: tuple[str, ...]
    weights: tuple[float, ...]
    intercept: float = 0.0
    prob_epsilon: float = _CLIP_EPS

    def __post_init__(self) -> None:
        if not self.model_version:
            raise ValueError("model_version must be non-empty")
        if self.method not in ("logit", "linear"):
            raise ValueError(f"Unsupported ensemble method: {self.method!r}")
        if not self.member_names:
            raise ValueError("EnsembleConfig requires at least one member")
        if len(self.member_names) != len(self.weights):
            raise ValueError("member_names and weights must have equal length")
        if len(set(self.member_names)) != len(self.member_names):
            raise ValueError("member_names must be unique")
        if not all(math.isfinite(w) for w in self.weights) or not math.isfinite(self.intercept):
            raise ValueError("weights and intercept must be finite")
        if not (0.0 < self.prob_epsilon < 0.5):
            raise ValueError("prob_epsilon must be strictly within (0, 0.5)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "method": self.method,
            "members": [
                {"name": name, "weight": round(float(w), 6)}
                for name, w in zip(self.member_names, self.weights)
            ],
            "intercept": round(float(self.intercept), 6),
            "prob_epsilon": self.prob_epsilon,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnsembleConfig:
        members = data["members"]
        return cls(
            model_version=str(data["model_version"]),
            method=data["method"],
            member_names=tuple(str(m["name"]) for m in members),
            weights=tuple(float(m["weight"]) for m in members),
            intercept=float(data.get("intercept", 0.0)),
            prob_epsilon=float(data.get("prob_epsilon", _CLIP_EPS)),
        )

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> EnsembleConfig:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


class EnsemblePredictor(IncrementalPredictor):
    """Combines any collection of Predictor instances into a single Predictor.

    Implements `IncrementalPredictor` so it plugs seamlessly into backtests,
    Monte Carlo season simulations, and daily publishing with zero downstream
    changes.
    """

    def __init__(
        self,
        members: Sequence[tuple[str, Predictor, float]],
        *,
        intercept: float = 0.0,
        method: CombineMethod = "logit",
        model_version: str | None = None,
        prob_epsilon: float = _CLIP_EPS,
    ) -> None:
        if not members:
            raise ValueError("EnsemblePredictor requires at least one member")
        if method not in ("logit", "linear"):
            raise ValueError(f"Unsupported ensemble method: {method!r}")

        self._members: list[tuple[str, Predictor, float]] = [
            (str(name), pred, float(weight)) for name, pred, weight in members
        ]
        self.intercept = float(intercept)
        self.method: CombineMethod = method
        self.prob_epsilon = float(prob_epsilon)
        self.model_version = (
            model_version
            if model_version is not None
            else f"ensemble-{method}-{'+'.join(name for name, _, _ in self._members)}"
        )
        self._history: list[Game] = []

    @classmethod
    def from_config(
        cls,
        config: EnsembleConfig,
        *,
        factory_overrides: dict[str, Callable[[], Predictor]] | None = None,
    ) -> EnsemblePredictor:
        members: list[tuple[str, Predictor, float]] = []
        for name, weight in zip(config.member_names, config.weights):
            factory = (
                factory_overrides[name]
                if (factory_overrides and name in factory_overrides)
                else get_predictor_factory(name)
            )
            members.append((name, factory(), weight))
        return cls(
            members,
            intercept=config.intercept,
            method=config.method,
            model_version=config.model_version,
            prob_epsilon=config.prob_epsilon,
        )

    def set_boxscores(self, boxscores: dict[int, Any]) -> None:
        """Forward completed-game boxscores to any boxscore-aware member predictors."""
        for _name, pred, _w in self._members:
            fn = getattr(pred, "set_boxscores", None)
            if callable(fn):
                fn(boxscores)

    def fit(
        self,
        games: Sequence[Game],
        prior: dict[str, Any] | None = None,
    ) -> None:
        self._history = list(games)
        for _name, pred, _w in self._members:
            pred.fit(games, prior=prior)

    def partial_fit(
        self,
        games: Sequence[Game],
        *,
        target_season: int | None = None,
        as_of_date: str | None = None,
    ) -> None:
        if games:
            self._history.extend(games)
        for _name, pred, _w in self._members:
            if isinstance(pred, IncrementalPredictor):
                pred.partial_fit(games, target_season=target_season, as_of_date=as_of_date)
            else:
                prior: dict[str, Any] = {}
                if target_season is not None:
                    prior["target_season"] = target_season
                if as_of_date is not None:
                    prior["as_of_date"] = as_of_date
                pred.fit(self._history, prior=prior or None)

    def predict_game(
        self,
        home_id: int,
        away_id: int,
        ctx: dict[str, Any] | None = None,
    ) -> float:
        neutral_site = bool(ctx.get("neutral_site", False)) if ctx else False
        member_probs = [pred.predict_game(home_id, away_id, ctx=ctx) for _, pred, _ in self._members]

        if self.method == "logit":
            b = 0.0 if neutral_site else self.intercept
            z = b + sum(w * _logit(p) for (_, _, w), p in zip(self._members, member_probs))
            prob = _sigmoid(z)
        else:
            if neutral_site:
                # Preserve P(A vs B) + P(B vs A) == 1.0 on neutral fields around 0.5.
                prob = 0.5 + sum(
                    w * (p - 0.5) for (_, _, w), p in zip(self._members, member_probs)
                )
            else:
                prob = self.intercept + sum(
                    w * p for (_, _, w), p in zip(self._members, member_probs)
                )

        eps = self.prob_epsilon
        return min(max(prob, eps), 1.0 - eps)

    def get_team_metrics(self) -> dict[int, dict[str, float]]:
        merged: dict[int, dict[str, float]] = {}
        for name, pred, _w in self._members:
            prefix = name.replace("-", "_")
            for tid, metrics in pred.get_team_metrics().items():
                slot = merged.setdefault(tid, {})
                for key, val in metrics.items():
                    slot[f"{prefix}__{key}"] = val
        return merged


def _solve_newton_logit(
    X: np.ndarray,
    y: np.ndarray,
    reg_diag: np.ndarray,
    *,
    max_iter: int = 40,
) -> np.ndarray:
    """Exact damped Newton-Raphson for L2-regularized logistic regression."""
    n_samples, dim = X.shape
    theta = np.zeros(dim, dtype=np.float64)
    for _ in range(max_iter):
        z = X @ theta
        p = _sigmoid_array(z)
        grad = (X.T @ (p - y)) / n_samples + reg_diag * theta
        w_diag = np.maximum(p * (1.0 - p), 1e-9)
        H = (X.T * w_diag) @ X / n_samples + np.diag(reg_diag)
        step = np.linalg.solve(H, grad)
        theta -= step
        if float(np.max(np.abs(step))) < 1e-11:
            break
    return theta


def fit_logit_stacker(
    prob_matrix: np.ndarray,
    outcomes: np.ndarray,
    *,
    l2: float = 1.0,
    non_negative: bool = True,
    max_iter: int = 50,
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized Logistic Regression on `logit(prob_matrix)` -> `(weights, intercept)`.

    Minimizes mean binary cross-entropy + `(l2 / (2 * N)) * ||w||^2` (intercept
    unpenalized). Uses exact full-Hessian Newton-Raphson (with active-set
    non-negativity when `non_negative=True`) so correlated models converge to
    machine precision in milliseconds.
    """
    X = _logit_array(np.asarray(prob_matrix, dtype=np.float64))
    y = np.asarray(outcomes, dtype=np.float64)
    n_samples, n_models = X.shape
    if n_samples == 0 or n_models == 0:
        raise ValueError("prob_matrix must be non-empty 2D array")

    reg = float(l2) / n_samples
    X_aug = np.hstack([X, np.ones((n_samples, 1), dtype=np.float64)])

    if not non_negative:
        reg_diag = np.full(n_models + 1, reg, dtype=np.float64)
        reg_diag[-1] = 1e-12
        theta = _solve_newton_logit(X_aug, y, reg_diag, max_iter=max_iter)
        return theta[:-1].copy(), float(theta[-1])

    # Active-set non-negative Newton-Raphson (exact KKT solution).
    active = np.ones(n_models, dtype=bool)
    w = np.zeros(n_models, dtype=np.float64)
    b = 0.0

    for _ in range(max(10, 4 * n_models)):
        free_idx = [i for i in range(n_models) if active[i]]
        cols = free_idx + [n_models]
        reg_sub = np.full(len(cols), reg, dtype=np.float64)
        reg_sub[-1] = 1e-12
        theta_sub = _solve_newton_logit(X_aug[:, cols], y, reg_sub, max_iter=max_iter)

        cand_w = np.zeros(n_models, dtype=np.float64)
        for pos, col_idx in enumerate(free_idx):
            cand_w[col_idx] = theta_sub[pos]
        cand_b = float(theta_sub[-1])

        # If any free weight went negative, drop the most negative one from the free set.
        if free_idx and np.min(cand_w[free_idx]) < -1e-12:
            worst = min(free_idx, key=lambda idx: cand_w[idx])
            active[worst] = False
            continue

        w = np.maximum(0.0, cand_w)
        b = cand_b

        # Verify KKT dual feasibility on zeroed variables: grad_i >= 0.
        z = X @ w + b
        p = _sigmoid_array(z)
        grad_w = (X.T @ (p - y)) / n_samples + reg * w
        zero_idx = [i for i in range(n_models) if not active[i]]
        if not zero_idx:
            break
        best_add = min(zero_idx, key=lambda idx: grad_w[idx])
        if grad_w[best_add] < -1e-9:
            active[best_add] = True
        else:
            break

    return w, float(b)


def fit_linear_stacker(
    prob_matrix: np.ndarray,
    outcomes: np.ndarray,
    *,
    l2: float = 1.0,
    non_negative: bool = True,
    max_iter: int = 50,
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized Linear Regression on raw probabilities -> `(weights, intercept)`.

    Minimizes mean squared error (Brier score) + `(l2 / (2 * N)) * ||w||^2`
    using exact closed-form normal equations (with active-set non-negativity
    when `non_negative=True`).
    """
    del max_iter
    X = np.asarray(prob_matrix, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.float64)
    n_samples, n_models = X.shape
    if n_samples == 0 or n_models == 0:
        raise ValueError("prob_matrix must be non-empty 2D array")

    reg = float(l2) / n_samples
    X_aug = np.hstack([X, np.ones((n_samples, 1), dtype=np.float64)])
    G_full = (X_aug.T @ X_aug) / n_samples
    rhs_full = (X_aug.T @ y) / n_samples

    def _solve_subset(cols: list[int]) -> np.ndarray:
        A = G_full[np.ix_(cols, cols)].copy()
        for k in range(len(cols) - 1):
            A[k, k] += reg
        A[-1, -1] += 1e-12
        return np.linalg.solve(A, rhs_full[cols])

    if not non_negative:
        theta = _solve_subset(list(range(n_models + 1)))
        return theta[:-1].copy(), float(theta[-1])

    active = np.ones(n_models, dtype=bool)
    w = np.zeros(n_models, dtype=np.float64)
    b = 0.0

    for _ in range(max(10, 4 * n_models)):
        free_idx = [i for i in range(n_models) if active[i]]
        cols = free_idx + [n_models]
        theta_sub = _solve_subset(cols)

        cand_w = np.zeros(n_models, dtype=np.float64)
        for pos, col_idx in enumerate(free_idx):
            cand_w[col_idx] = theta_sub[pos]
        cand_b = float(theta_sub[-1])

        if free_idx and np.min(cand_w[free_idx]) < -1e-12:
            worst = min(free_idx, key=lambda idx: cand_w[idx])
            active[worst] = False
            continue

        w = np.maximum(0.0, cand_w)
        b = cand_b

        r = X @ w + b - y
        grad_w = (X.T @ r) / n_samples + reg * w
        zero_idx = [i for i in range(n_models) if not active[i]]
        if not zero_idx:
            break
        best_add = min(zero_idx, key=lambda idx: grad_w[idx])
        if grad_w[best_add] < -1e-10:
            active[best_add] = True
        else:
            break

    return w, float(b)


def predict_stacked(
    prob_matrix: np.ndarray,
    weights: np.ndarray,
    intercept: float,
    *,
    method: CombineMethod = "logit",
) -> np.ndarray:
    """Apply fitted stacker weights to a 2D probability matrix."""
    P = np.asarray(prob_matrix, dtype=np.float64)
    if method == "logit":
        probs = _sigmoid_array(_logit_array(P) @ weights + intercept)
    else:
        probs = P @ weights + intercept
    return np.clip(probs, _CLIP_EPS, 1.0 - _CLIP_EPS)


@dataclass(frozen=True)
class EnsembleEvalResult:
    """Strict Leave-One-Season-Out (LOSO) evaluation result for a model combination."""

    member_names: tuple[str, ...]
    method: CombineMethod
    loso_predictions: list[GamePrediction]
    log_loss: float
    brier_score: float
    accuracy: float
    ece: float
    full_weights: tuple[float, ...]
    full_intercept: float


def align_oof_predictions(
    oof_by_model: dict[str, Sequence[GamePrediction]],
    model_names: Sequence[str],
) -> tuple[list[GamePrediction], np.ndarray, np.ndarray, np.ndarray]:
    """Align OOF predictions across `model_names` strictly by common `game_pk`.

    Returns `(ref_rows, prob_matrix, outcomes, seasons)`.
    """
    if not model_names:
        raise ValueError("model_names must be non-empty")

    maps = [{p.game_pk: p for p in oof_by_model[name]} for name in model_names]
    base_list = oof_by_model[model_names[0]]

    ref_rows: list[GamePrediction] = []
    prob_rows: list[list[float]] = []
    outcomes: list[float] = []
    seasons: list[int] = []

    for row in base_list:
        pk = row.game_pk
        if all(pk in m for m in maps[1:]):
            ref_rows.append(row)
            prob_rows.append([m[pk].home_win_prob for m in maps])
            outcomes.append(row.home_won)
            seasons.append(row.season)

    if not ref_rows:
        raise ValueError("No overlapping game_pks across selected models")

    return (
        ref_rows,
        np.asarray(prob_rows, dtype=np.float64),
        np.asarray(outcomes, dtype=np.float64),
        np.asarray(seasons, dtype=np.int32),
    )


def evaluate_ensemble_loso(
    oof_by_model: dict[str, Sequence[GamePrediction]],
    member_names: Sequence[str],
    *,
    method: CombineMethod = "logit",
    l2: float = 1.0,
    non_negative: bool = True,
) -> EnsembleEvalResult:
    """Evaluate a combination of models using strict Leave-One-Season-Out stacking.

    For each season S in the aligned OOF predictions:
      - Fit combiner weights strictly on all seasons != S.
      - Predict every game in season S out-of-sample.

    Also fits final weights across all seasons for serialization/inspection.
    """
    names = tuple(member_names)
    ref_rows, P, y, seasons = align_oof_predictions(oof_by_model, names)
    unique_seasons = sorted(set(int(s) for s in seasons))
    if len(unique_seasons) < 2:
        raise ValueError("LOSO ensemble evaluation requires at least 2 evaluated seasons")

    fitter = fit_logit_stacker if method == "logit" else fit_linear_stacker

    loso_probs = np.empty(len(y), dtype=np.float64)
    for held_season in unique_seasons:
        val_mask = seasons == held_season
        train_mask = ~val_mask
        w_fold, b_fold = fitter(
            P[train_mask],
            y[train_mask],
            l2=l2,
            non_negative=non_negative,
        )
        loso_probs[val_mask] = predict_stacked(P[val_mask], w_fold, b_fold, method=method)

    # Fit full dev-set weights for reporting & optional saving.
    w_full, b_full = fitter(P, y, l2=l2, non_negative=non_negative)

    loso_preds = [
        GamePrediction(
            game_pk=row.game_pk,
            season=row.season,
            completion_date=row.completion_date,
            date=row.date,
            home_team_id=row.home_team_id,
            away_team_id=row.away_team_id,
            home_win_prob=float(prob),
            home_won=row.home_won,
        )
        for row, prob in zip(ref_rows, loso_probs)
    ]

    probs_list = loso_probs.tolist()
    y_list = y.tolist()
    ece, _ = compute_calibration(probs_list, y_list, n_bins=10)
    acc = float(np.mean((loso_probs >= 0.5) == (y >= 0.5)))

    return EnsembleEvalResult(
        member_names=names,
        method=method,
        loso_predictions=loso_preds,
        log_loss=compute_log_loss(probs_list, y_list),
        brier_score=compute_brier_score(probs_list, y_list),
        accuracy=acc,
        ece=ece,
        full_weights=tuple(float(v) for v in w_full),
        full_intercept=float(b_full),
    )


def format_ensemble_report(
    eval_results: Sequence[EnsembleEvalResult],
    *,
    single_oof: dict[str, Sequence[GamePrediction]],
    home_ref_preds: Sequence[GamePrediction] | None = None,
) -> str:
    """Format a comparison table of base models and stacked ensemble combinations."""
    # Find best single base model for paired bootstrap reference.
    single_scores: list[tuple[float, str, float, float, float]] = []
    for name, preds in single_oof.items():
        probs = [p.home_win_prob for p in preds]
        ys = [p.home_won for p in preds]
        ll = compute_log_loss(probs, ys)
        br = compute_brier_score(probs, ys)
        acc = sum(int((p >= 0.5) == (y >= 0.5)) for p, y in zip(probs, ys)) / len(probs)
        ece, _ = compute_calibration(probs, ys)
        single_scores.append((ll, name, br, acc, ece))
    single_scores.sort()

    best_single_ll, best_single_name, _, _, _ = single_scores[0]
    best_single_preds = single_oof[best_single_name]
    home_brier = (
        compute_brier_score(
            [p.home_win_prob for p in home_ref_preds],
            [p.home_won for p in home_ref_preds],
        )
        if home_ref_preds
        else None
    )

    lines = [
        f"Base Models ({len(best_single_preds):,} games):",
        f"  {'Model':<28} {'LogLoss':>9} {'Brier':>9} {'BSS':>8} {'Acc':>7} {'ECE':>7}",
        "  " + "-" * 73,
    ]
    for ll, name, br, acc, ece in single_scores:
        bss = (
            f"{compute_brier_skill_score(br, home_brier) * 100:+7.2f}%"
            if home_brier is not None
            else f"{'n/a':>8}"
        )
        lines.append(f"  {name:<28} {ll:>9.5f} {br:>9.5f} {bss:>8} {acc * 100:>6.2f}% {ece:>7.4f}")

    ranked = sorted(eval_results, key=lambda r: r.log_loss)
    lines.extend(
        [
            "",
            f"Ensembles (Strict Leave-One-Season-Out CV; Δ vs best single '{best_single_name}' = {best_single_ll:.5f}):",
            f"  {'Combination':<34} {'LogLoss':>9} {'dLL vs best single (95% CI)':>28} {'Brier':>9} {'Acc':>7} {'ECE':>7}",
            "  " + "-" * 100,
        ]
    )

    for res in ranked:
        label = " + ".join(res.member_names)
        delta = paired_bootstrap_delta(res.loso_predictions, best_single_preds, n_resamples=1000, seed=42)
        d_str = f"{delta.log_loss_delta:+.5f} [{delta.log_loss_ci_low:+.5f},{delta.log_loss_ci_high:+.5f}]"
        lines.append(
            f"  {label:<34} {res.log_loss:>9.5f} {d_str:>28} "
            f"{res.brier_score:>9.5f} {res.accuracy * 100:>6.2f}% {res.ece:>7.4f}"
        )

    best_ens = ranked[0]
    lines.append("")
    lines.append(
        f"Best combination fitted weights (method={best_ens.method}, full dev set, intercept={best_ens.full_intercept:+.4f}):"
    )
    for name, w in zip(best_ens.member_names, best_ens.full_weights):
        lines.append(f"  {name:<20}: {w:+.4f}")
    return "\n".join(lines)


def main(
    argv: list[str] | None = None,
    *,
    storage: Storage | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Test any combination of registered MLB predictors via out-of-sample stacking."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help=f"Two or more registered model names (available: {', '.join(list_registered_models())}).",
    )
    parser.add_argument(
        "--method",
        choices=("logit", "linear"),
        default="logit",
        help="Stacking combiner: 'logit' (log-odds logistic regression, default) or 'linear' (probability OLS).",
    )
    parser.add_argument(
        "--l2",
        type=float,
        default=1.0,
        help="L2 regularization strength on ensemble weights (default: 1.0).",
    )
    parser.add_argument(
        "--allow-negative",
        action="store_true",
        help="Allow negative ensemble weights (default enforces w_i >= 0 for stability).",
    )
    parser.add_argument(
        "--all-subsets",
        action="store_true",
        help="Evaluate every subset of size >= 2 from --models via strict LOSO CV.",
    )
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=None,
        help="Archived seasons to load (default: auto-discover archive/games_*.parquet).",
    )
    parser.add_argument(
        "--eval-seasons",
        type=int,
        nargs="+",
        default=None,
        help="Seasons to evaluate (default: dev set excluding first burn-in and final holdout season).",
    )
    parser.add_argument(
        "--include-holdout",
        action="store_true",
        help="Include the final archived season (e.g. 2026) in default --eval-seasons.",
    )
    parser.add_argument(
        "--exclude-2020",
        action="store_true",
        help="Exclude 2020 from evaluated seasons.",
    )
    parser.add_argument(
        "--save-config",
        type=Path,
        default=None,
        help="Optional path to save the top ensemble's EnsembleConfig JSON.",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=Path(os.environ.get("MLB_STORAGE_DIR", "data")),
        help="Root directory for LocalStorage archives (default: ./data).",
    )
    args = parser.parse_args(argv)

    selected = list(dict.fromkeys(args.models))
    if len(selected) < 2:
        parser.error("--models requires at least 2 distinct model names.")

    active_storage = storage if storage is not None else LocalStorage(args.storage_dir)
    seasons = (
        sorted(set(args.seasons))
        if args.seasons is not None
        else discover_archived_seasons(args.storage_dir)
    )
    if args.eval_seasons is not None:
        eval_seasons = sorted(set(args.eval_seasons))
    else:
        eval_seasons = seasons[1:-1] if (len(seasons) >= 3 and not args.include_holdout) else seasons[1:]
    if args.exclude_2020:
        eval_seasons = [y for y in eval_seasons if y != 2020]

    all_games: list[Game] = []
    for y in seasons:
        all_games.extend(load_archived_season(y, active_storage))
    boxscores = load_optional_boxscores(seasons, active_storage) or None

    t0 = time.perf_counter()
    oof_by_model: dict[str, list[GamePrediction]] = {}
    for name in selected:
        _, preds = evaluate_walk_forward_predictions(
            get_predictor_factory(name),
            all_games,
            eval_seasons=eval_seasons,
            boxscores=boxscores,
        )
        oof_by_model[name] = preds

    # Optionally compute baseline-home for BSS display if not already in selected.
    if "baseline-home" in oof_by_model:
        home_preds = oof_by_model["baseline-home"]
    else:
        _, home_preds = evaluate_walk_forward_predictions(
            get_predictor_factory("baseline-home"),
            all_games,
            eval_seasons=eval_seasons,
        )

    combos: list[tuple[str, ...]] = []
    if args.all_subsets:
        for r in range(2, len(selected) + 1):
            combos.extend(itertools.combinations(selected, r))
    else:
        combos.append(tuple(selected))

    eval_results = [
        evaluate_ensemble_loso(
            oof_by_model,
            combo,
            method=args.method,
            l2=args.l2,
            non_negative=not args.allow_negative,
        )
        for combo in combos
    ]
    elapsed = time.perf_counter() - t0

    print(
        f"Evaluated {len(selected)} base models + {len(eval_results)} ensemble(s) "
        f"across {eval_seasons} in {elapsed:.2f}s (method={args.method}, l2={args.l2}, "
        f"non_negative={not args.allow_negative})\n"
    )
    print(format_ensemble_report(eval_results, single_oof=oof_by_model, home_ref_preds=home_preds))

    if args.save_config is not None:
        best = min(eval_results, key=lambda r: r.log_loss)
        cfg = EnsembleConfig(
            model_version=f"ensemble-{best.method}-v1",
            method=best.method,
            member_names=best.member_names,
            weights=best.full_weights,
            intercept=best.full_intercept,
        )
        cfg.save_json(args.save_config)
        print(f"\nSaved best ensemble config -> {args.save_config}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
