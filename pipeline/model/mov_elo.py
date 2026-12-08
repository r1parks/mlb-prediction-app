"""Margin-of-Victory Elo predictor (elo-mov-v1).

Extends Basic Elo with sublinear run-differential scaling, favorite
autocorrelation dampening, blowout capping, and extra-inning margin capping:

    eff_margin = 1 if (cap_extra_innings and innings > 9) else min(|R_H - R_A|, margin_cap)
    autocorr   = 2.2 / (2.2 + autocorr_coef * elo_diff_winner)
    multiplier = (eff_margin ** mov_exponent) * autocorr
    delta      = k_factor * multiplier * (actual_home_win - expected_home_win)

Implements `IncrementalPredictor` with strict `as_of_date` lookahead guards and
idempotent `partial_fit` deduplication by `game_pk`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pipeline.games import chronological_key, game_winner_loser, is_completed_regular_game
from pipeline.ingest.normalize import Game
from pipeline.model.base import IncrementalPredictor


@dataclass(frozen=True)
class MovEloParams:
    """Versioned hyperparameters for MovEloPredictor."""

    model_version: str = "elo-mov-v1"
    initial_rating: float = 1500.0
    k_factor: float = 2.5
    home_field_advantage: float = 23.0
    offseason_regression: float = 0.30
    mov_exponent: float = 0.60
    autocorr_coef: float = 0.001
    margin_cap: int = 10
    cap_extra_innings: bool = True
    prob_epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if not self.model_version:
            raise ValueError("model_version must be non-empty")
        if not math.isfinite(self.initial_rating):
            raise ValueError("initial_rating must be finite")
        if not math.isfinite(self.k_factor) or self.k_factor <= 0:
            raise ValueError("k_factor must be > 0")
        if not math.isfinite(self.home_field_advantage):
            raise ValueError("home_field_advantage must be finite")
        if not math.isfinite(self.offseason_regression) or not (0.0 <= self.offseason_regression <= 1.0):
            raise ValueError("offseason_regression must be within [0.0, 1.0]")
        if not math.isfinite(self.mov_exponent) or self.mov_exponent < 0.0:
            raise ValueError("mov_exponent must be >= 0")
        if not math.isfinite(self.autocorr_coef) or self.autocorr_coef < 0.0:
            raise ValueError("autocorr_coef must be >= 0")
        if self.margin_cap < 1:
            raise ValueError("margin_cap must be >= 1")
        if not math.isfinite(self.prob_epsilon) or not (0.0 < self.prob_epsilon < 0.5):
            raise ValueError("prob_epsilon must be strictly within (0.0, 0.5)")


class MovEloPredictor(IncrementalPredictor):
    """Margin-of-Victory Elo predictor trained chronologically on regular-season games."""

    def __init__(self, params: MovEloParams | None = None) -> None:
        self.params = params if params is not None else MovEloParams()
        self.model_version = self.params.model_version
        self._ratings: dict[int, float] = {}
        self._last_season: int | None = None
        self._seen_game_pks: set[int] = set()

    def get_rating(self, team_id: int) -> float:
        """Return current rating for `team_id`, defaulting to `initial_rating`."""
        return self._ratings.get(team_id, self.params.initial_rating)

    def regress_for_offseason(self, steps: int = 1) -> None:
        """Apply linear offseason regression toward `initial_rating` `steps` times."""
        if steps <= 0:
            return
        mean = self.params.initial_rating
        factor = (1.0 - self.params.offseason_regression) ** steps
        for team_id, rating in self._ratings.items():
            self._ratings[team_id] = mean + factor * (rating - mean)

    def _advance_season_if_needed(self, season: int) -> None:
        if self._last_season is None:
            self._last_season = season
            return
        if season > self._last_season:
            self.regress_for_offseason(season - self._last_season)
            self._last_season = season

    def _raw_expected_home_prob(self, home_id: int, away_id: int, *, neutral_site: bool = False) -> float:
        hfa = 0.0 if neutral_site else self.params.home_field_advantage
        diff = self.get_rating(home_id) + hfa - self.get_rating(away_id)
        return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))

    def _mov_multiplier(self, game: Game, *, elo_diff_winner: float) -> float:
        assert game.home_runs is not None and game.away_runs is not None
        raw_margin = max(1, abs(int(game.home_runs) - int(game.away_runs)))
        is_extra = game.innings is not None and int(game.innings) > 9
        eff_margin = 1 if (self.params.cap_extra_innings and is_extra) else min(raw_margin, self.params.margin_cap)

        base_mult = float(eff_margin) ** self.params.mov_exponent
        if self.params.autocorr_coef > 0.0:
            denom = 2.2 + self.params.autocorr_coef * elo_diff_winner
            ac = 2.2 / max(denom, 0.5)
        else:
            ac = 1.0
        return base_mult * ac

    def _apply_regular_game(self, game: Game) -> None:
        if game.game_pk in self._seen_game_pks:
            return

        self._advance_season_if_needed(game.season)
        winner_id, _ = game_winner_loser(game)
        assert game.home_team_id is not None and game.away_team_id is not None

        home_id = game.home_team_id
        away_id = game.away_team_id
        home_rating = self.get_rating(home_id)
        away_rating = self.get_rating(away_id)
        diff = home_rating + self.params.home_field_advantage - away_rating
        expected_home = 1.0 / (1.0 + 10.0 ** (-diff / 400.0))
        actual_home = 1.0 if winner_id == home_id else 0.0

        elo_diff_winner = diff if actual_home == 1.0 else -diff
        mult = self._mov_multiplier(game, elo_diff_winner=elo_diff_winner)
        delta = self.params.k_factor * mult * (actual_home - expected_home)

        self._ratings[home_id] = home_rating + delta
        self._ratings[away_id] = away_rating - delta
        self._seen_game_pks.add(game.game_pk)

    def fit(
        self,
        games: Sequence[Game],
        prior: dict[str, Any] | None = None,
    ) -> None:
        """Reset ratings and train chronologically on completed regular-season games."""
        self._ratings = {}
        self._last_season = None
        self._seen_game_pks = set()

        target_season: int | None = None
        as_of_date: str | None = None
        if prior:
            if prior.get("ratings"):
                self._ratings = {int(tid): float(r) for tid, r in prior["ratings"].items()}
            if prior.get("last_season") is not None:
                self._last_season = int(prior["last_season"])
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
        """Incrementally update MOV Elo ratings from newly completed regular-season games."""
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
        for game in trainable:
            self._apply_regular_game(game)

        if target_season is not None:
            self._advance_season_if_needed(target_season)

    def predict_game(
        self,
        home_id: int,
        away_id: int,
        ctx: dict[str, Any] | None = None,
    ) -> float:
        neutral_site = bool(ctx.get("neutral_site", False)) if ctx else False
        prob = self._raw_expected_home_prob(home_id, away_id, neutral_site=neutral_site)
        eps = self.params.prob_epsilon
        return min(max(prob, eps), 1.0 - eps)

    def get_team_metrics(self) -> dict[int, dict[str, float]]:
        return {
            tid: {"elo_mov": round(rating, 2)}
            for tid, rating in sorted(self._ratings.items())
        }
