"""Exponentially-decayed online Ridge SRS (Simple Rating System) predictor.

Models each completed regular-season game's signed sublinear run margin:
    y_g = sign(R_H - R_A) * (eff_margin ** margin_exponent)
        ≈ hfa_runs + s_home - s_away

Maintains exponentially time-decayed normal equations `(A = X^T W X, b = X^T W y)`
incrementally in O(1) per game with:
  - In-season exponential decay (`half_life_days`)
  - Offseason carryover decay (`season_carry`) at each season boundary
  - Ridge regularization (`ridge_lambda`) shrinking small-sample ratings to 0
  - Exact daily solve `(A + diag(lambda)) @ beta = b` cached until the next update
  - Decoupled logistic calibration `P(home) = sigmoid(logit_scale * (s_H - s_A) + hfa_logit)`

Implements `IncrementalPredictor` with strict `as_of_date` lookahead guards and
idempotent `partial_fit` deduplication by `game_pk`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

from pipeline.games import chronological_key, game_winner_loser, is_completed_regular_game
from pipeline.ingest.normalize import Game
from pipeline.model.base import IncrementalPredictor


@dataclass(frozen=True)
class SrsParams:
    """Versioned hyperparameters for SrsPredictor."""

    model_version: str = "srs-v1"
    ridge_lambda: float = 60.0
    hfa_ridge: float = 1.0
    half_life_days: float = 90.0
    season_carry: float = 0.60
    margin_exponent: float = 0.80
    margin_cap: int = 10
    cap_extra_innings: bool = True
    logit_scale: float = 0.827
    hfa_logit: float = 0.131
    prob_epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if not self.model_version:
            raise ValueError("model_version must be non-empty")
        if not math.isfinite(self.ridge_lambda) or self.ridge_lambda <= 0.0:
            raise ValueError("ridge_lambda must be > 0")
        if not math.isfinite(self.hfa_ridge) or self.hfa_ridge <= 0.0:
            raise ValueError("hfa_ridge must be > 0")
        if not math.isfinite(self.half_life_days) or self.half_life_days < 0.0:
            raise ValueError("half_life_days must be >= 0")
        if not math.isfinite(self.season_carry) or not (0.0 <= self.season_carry <= 1.0):
            raise ValueError("season_carry must be within [0.0, 1.0]")
        if not math.isfinite(self.margin_exponent) or self.margin_exponent <= 0.0:
            raise ValueError("margin_exponent must be > 0")
        if self.margin_cap < 1:
            raise ValueError("margin_cap must be >= 1")
        if not math.isfinite(self.logit_scale) or self.logit_scale <= 0.0:
            raise ValueError("logit_scale must be > 0")
        if not math.isfinite(self.hfa_logit):
            raise ValueError("hfa_logit must be finite")
        if not math.isfinite(self.prob_epsilon) or not (0.0 < self.prob_epsilon < 0.5):
            raise ValueError("prob_epsilon must be strictly within (0.0, 0.5)")


class SrsPredictor(IncrementalPredictor):
    """Online exponentially-decayed Ridge SRS predictor."""

    def __init__(self, params: SrsParams | None = None) -> None:
        self.params = params if params is not None else SrsParams()
        self.model_version = self.params.model_version
        self._reset_state()

    def _reset_state(self) -> None:
        # Index 0 is the home-field intercept column; indices 1..N are teams.
        self._tid_to_idx: dict[int, int] = {}
        self._idx_to_tid: dict[int, int] = {}
        self._A = np.zeros((1, 1), dtype=np.float64)
        self._b = np.zeros(1, dtype=np.float64)
        self._last_season: int | None = None
        self._last_ord: int | None = None
        self._seen_game_pks: set[int] = set()
        self._cached_ratings: dict[int, float] | None = None

    def _ensure_team(self, team_id: int) -> int:
        idx = self._tid_to_idx.get(team_id)
        if idx is not None:
            return idx
        new_idx = self._A.shape[0]
        self._tid_to_idx[team_id] = new_idx
        self._idx_to_tid[new_idx] = team_id

        new_A = np.zeros((new_idx + 1, new_idx + 1), dtype=np.float64)
        new_A[:new_idx, :new_idx] = self._A
        self._A = new_A

        new_b = np.zeros(new_idx + 1, dtype=np.float64)
        new_b[:new_idx] = self._b
        self._b = new_b
        self._cached_ratings = None
        return new_idx

    def _advance_time(self, season: int, cur_ord: int | None) -> None:
        if self._last_season is not None and season > self._last_season:
            decay = self.params.season_carry ** (season - self._last_season)
            self._A *= decay
            self._b *= decay
            self._last_season = season
            self._last_ord = cur_ord
            self._cached_ratings = None
            return

        if self._last_season is None:
            self._last_season = season
            self._last_ord = cur_ord
            return

        if (
            cur_ord is not None
            and self._last_ord is not None
            and cur_ord > self._last_ord
            and self.params.half_life_days > 0.0
        ):
            decay = 0.5 ** ((cur_ord - self._last_ord) / self.params.half_life_days)
            self._A *= decay
            self._b *= decay
            self._last_ord = cur_ord
            self._cached_ratings = None
        elif cur_ord is not None and self._last_ord is None:
            self._last_ord = cur_ord

    def _solve_ratings(self) -> dict[int, float]:
        if self._cached_ratings is not None:
            return self._cached_ratings

        dim = self._A.shape[0]
        if dim <= 1:
            self._cached_ratings = {}
            return self._cached_ratings

        M = self._A.copy()
        M[0, 0] += self.params.hfa_ridge
        for i in range(1, dim):
            M[i, i] += self.params.ridge_lambda

        beta = np.linalg.solve(M, self._b)
        self._cached_ratings = {
            self._idx_to_tid[i]: float(beta[i]) for i in range(1, dim)
        }
        return self._cached_ratings

    def get_rating(self, team_id: int) -> float:
        """Return current opponent-adjusted SRS rating for `team_id` (0.0 = league average)."""
        return self._solve_ratings().get(team_id, 0.0)

    def _target_margin(self, game: Game) -> float:
        winner_id, _ = game_winner_loser(game)
        assert game.home_team_id is not None
        assert game.home_runs is not None and game.away_runs is not None
        raw_margin = max(1, abs(int(game.home_runs) - int(game.away_runs)))
        is_extra = game.innings is not None and int(game.innings) > 9
        eff_margin = 1 if (self.params.cap_extra_innings and is_extra) else min(raw_margin, self.params.margin_cap)
        sign = 1.0 if winner_id == game.home_team_id else -1.0
        return sign * (float(eff_margin) ** self.params.margin_exponent)

    def fit(
        self,
        games: Sequence[Game],
        prior: dict[str, Any] | None = None,
    ) -> None:
        self._reset_state()
        target_season: int | None = None
        as_of_date: str | None = None
        if prior:
            if prior.get("target_season") is not None:
                target_season = int(prior["target_season"])
            if prior.get("as_of_date") is not None:
                as_of_date = str(prior["as_of_date"])
        self.partial_fit(games, target_season=target_season, as_of_date=as_of_date)

    def partial_fit(
        self,
        games: Sequence[Game],
        *,
        target_season: int | None = None,
        as_of_date: str | None = None,
    ) -> None:
        trainable: list[Game] = []
        for g in games:
            if not is_completed_regular_game(g):
                continue
            if as_of_date is not None:
                assert g.completion_date is not None
                if g.completion_date >= as_of_date:
                    raise ValueError(
                        f"Lookahead leakage: game {g.game_pk} completed on {g.completion_date} "
                        f"is not strictly before as_of_date={as_of_date}"
                    )
            trainable.append(g)

        trainable.sort(key=chronological_key)

        for g in trainable:
            if g.game_pk in self._seen_game_pks:
                continue
            assert g.completion_date is not None
            assert g.home_team_id is not None and g.away_team_id is not None
            cur_ord = date.fromisoformat(g.completion_date).toordinal()
            self._advance_time(g.season, cur_ord)

            hi = self._ensure_team(g.home_team_id)
            ai = self._ensure_team(g.away_team_id)
            target = self._target_margin(g)

            # Update normal equations for x = [hfa=+1, s_hi=+1, s_ai=-1]
            self._A[0, 0] += 1.0
            self._A[hi, hi] += 1.0
            self._A[ai, ai] += 1.0
            self._A[hi, ai] -= 1.0
            self._A[ai, hi] -= 1.0
            self._A[0, hi] += 1.0
            self._A[hi, 0] += 1.0
            self._A[0, ai] -= 1.0
            self._A[ai, 0] -= 1.0

            self._b[0] += target
            self._b[hi] += target
            self._b[ai] -= target

            self._seen_game_pks.add(g.game_pk)
            self._cached_ratings = None

        if target_season is not None:
            self._advance_time(target_season, None)

    def predict_game(
        self,
        home_id: int,
        away_id: int,
        ctx: dict[str, Any] | None = None,
    ) -> float:
        neutral_site = bool(ctx.get("neutral_site", False)) if ctx else False
        ratings = self._solve_ratings()
        diff = ratings.get(home_id, 0.0) - ratings.get(away_id, 0.0)
        hfa = 0.0 if neutral_site else self.params.hfa_logit
        z = max(-20.0, min(20.0, self.params.logit_scale * diff + hfa))
        p = 1.0 / (1.0 + math.exp(-z))
        eps = self.params.prob_epsilon
        return min(max(p, eps), 1.0 - eps)

    def get_team_metrics(self) -> dict[int, dict[str, float]]:
        ratings = self._solve_ratings()
        return {
            tid: {"srs": round(val, 3)}
            for tid, val in sorted(ratings.items())
        }
