"""Basic Elo baseline predictor (elo-v1).

Implements Section 4 of the Technical Design Document:
- Trains strictly on completed official regular-season games (game_type == "R")
  processed in chronological order; postseason games do not update Elo in v1.
- Applies linear offseason regression toward `initial_rating` (1500) at each
  `Game.season` boundary (and up to an optional `target_season` in preseason).
- Uses stepwise binary win/loss updates with fixed K-factor and home-field
  advantage (HFA), clamping predicted probabilities strictly inside (0, 1).
- Guards against lookahead leakage when `as_of_date` is provided and makes
  `partial_fit` idempotent by tracking already-processed `game_pk`s.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pipeline.games import chronological_key, game_winner_loser, is_completed_regular_game
from pipeline.ingest.normalize import Game
from pipeline.model.base import IncrementalPredictor

DEFAULT_PARAMS_PATH = Path(__file__).resolve().parent / "params.json"


@dataclass(frozen=True)
class EloParams:
    """Versioned hyperparameters for BasicEloPredictor."""

    model_version: str
    initial_rating: float
    k_factor: float
    home_field_advantage: float
    offseason_regression: float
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
        if not math.isfinite(self.prob_epsilon) or not (0.0 < self.prob_epsilon < 0.5):
            raise ValueError("prob_epsilon must be strictly within (0.0, 0.5)")


def load_elo_params(path: Path | None = None) -> EloParams:
    """Load and validate EloParams from params.json."""
    target = path if path is not None else DEFAULT_PARAMS_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    return EloParams(
        model_version=str(raw["model_version"]),
        initial_rating=float(raw["initial_rating"]),
        k_factor=float(raw["k_factor"]),
        home_field_advantage=float(raw["home_field_advantage"]),
        offseason_regression=float(raw["offseason_regression"]),
        prob_epsilon=float(raw.get("prob_epsilon", 1e-6)),
    )


class BasicEloPredictor(IncrementalPredictor):
    """Lightweight stepwise binary Elo model (elo-v1)."""

    def __init__(self, params: EloParams | None = None) -> None:
        self.params = params if params is not None else load_elo_params()
        self.model_version = self.params.model_version
        self._ratings: dict[int, float] = {}
        self._last_season: int | None = None
        self._seen_game_pks: set[int] = set()

    def get_rating(self, team_id: int) -> float:
        """Return current Elo rating for `team_id`, defaulting to initial_rating."""
        return self._ratings.get(team_id, self.params.initial_rating)

    def regress_for_offseason(self, steps: int = 1) -> None:
        """Apply linear offseason regression toward initial_rating `steps` times."""
        if steps <= 0:
            return
        mean = self.params.initial_rating
        reg = self.params.offseason_regression
        factor = (1.0 - reg) ** steps
        for team_id, rating in self._ratings.items():
            self._ratings[team_id] = mean + factor * (rating - mean)

    def _advance_season_if_needed(self, season: int) -> None:
        if self._last_season is None:
            self._last_season = season
            return
        if season < self._last_season:
            raise ValueError(
                f"Cannot incrementally process season {season} after season {self._last_season}"
            )
        if season > self._last_season:
            self.regress_for_offseason(steps=season - self._last_season)
            self._last_season = season

    def _update_single_game(self, game: Game) -> None:
        if game.game_pk in self._seen_game_pks:
            return
        self._advance_season_if_needed(game.season)

        winner_id, _ = game_winner_loser(game)
        home_id = game.home_team_id
        away_id = game.away_team_id
        assert home_id is not None and away_id is not None

        r_home = self.get_rating(home_id)
        r_away = self.get_rating(away_id)
        expected_home = self._raw_win_prob(r_home, r_away, neutral_site=False)
        actual_home = 1.0 if winner_id == home_id else 0.0
        delta = self.params.k_factor * (actual_home - expected_home)

        self._ratings[home_id] = r_home + delta
        self._ratings[away_id] = r_away - delta
        self._seen_game_pks.add(game.game_pk)

    def partial_fit(
        self,
        games: Sequence[Game],
        *,
        target_season: int | None = None,
        as_of_date: str | None = None,
    ) -> None:
        """Incrementally update Elo ratings from newly completed regular-season games.

        Idempotent across overlapping batches (already-seen `game_pk`s are skipped).
        When `as_of_date` is provided, raises ValueError if any completed regular-season
        game has `completion_date >= as_of_date` (anti-lookahead guard).
        """
        trainable: list[Game] = []
        for g in games:
            if not is_completed_regular_game(g):
                continue
            if as_of_date is not None and g.completion_date is not None and g.completion_date >= as_of_date:
                raise ValueError(
                    f"Lookahead violation: game {g.game_pk} completed on {g.completion_date} "
                    f">= as_of_date {as_of_date}"
                )
            trainable.append(g)

        trainable.sort(key=chronological_key)
        for game in trainable:
            self._update_single_game(game)

        if target_season is not None and self._last_season is not None and target_season > self._last_season:
            self.regress_for_offseason(steps=target_season - self._last_season)
            self._last_season = target_season

    def fit(
        self,
        games: Sequence[Game],
        prior: dict[str, Any] | None = None,
    ) -> None:
        """Reset ratings from optional prior and fit chronologically on regular-season games.

        Supported `prior` keys (all optional):
        - `ratings`: mapping of `{team_id: float}` initial ratings.
        - `last_season`: int season corresponding to `ratings`.
        - `target_season`: int active season (triggers winter regression when 0 games
          have been completed yet in `target_season`, e.g., preseason).
        - `as_of_date`: YYYY-MM-DD cutoff guard rejecting any game with
          `completion_date >= as_of_date`.
        - `team_ids`: iterable of team IDs to ensure every club appears in `get_team_metrics()`
          at `initial_rating` even before playing a game.
        """
        self._ratings = {}
        self._last_season = None
        self._seen_game_pks = set()
        target_season: int | None = None
        as_of_date: str | None = None

        if prior is not None:
            raw_ratings = prior.get("ratings")
            if isinstance(raw_ratings, dict):
                self._ratings = {int(tid): float(val) for tid, val in raw_ratings.items()}
            if prior.get("last_season") is not None:
                self._last_season = int(prior["last_season"])
            if prior.get("target_season") is not None:
                target_season = int(prior["target_season"])
            if prior.get("as_of_date") is not None:
                as_of_date = str(prior["as_of_date"])
            raw_team_ids = prior.get("team_ids")
            if raw_team_ids is not None:
                for tid in raw_team_ids:
                    self._ratings.setdefault(int(tid), self.params.initial_rating)

        self.partial_fit(games, target_season=target_season, as_of_date=as_of_date)

    def _raw_win_prob(self, r_home: float, r_away: float, *, neutral_site: bool) -> float:
        hfa = 0.0 if neutral_site else self.params.home_field_advantage
        diff = (r_home + hfa - r_away) / 400.0
        if diff >= 15.0:
            return 1.0 - self.params.prob_epsilon
        if diff <= -15.0:
            return self.params.prob_epsilon
        prob = 1.0 / (1.0 + 10.0 ** (-diff))
        return min(max(prob, self.params.prob_epsilon), 1.0 - self.params.prob_epsilon)

    def predict_game(
        self,
        home_id: int,
        away_id: int,
        ctx: dict[str, Any] | None = None,
    ) -> float:
        """Predict P(home win) clamped strictly within [prob_epsilon, 1 - prob_epsilon]."""
        neutral_site = bool(ctx.get("neutral_site", False)) if ctx else False
        return self._raw_win_prob(
            self.get_rating(home_id),
            self.get_rating(away_id),
            neutral_site=neutral_site,
        )

    def get_team_metrics(self) -> dict[int, dict[str, float]]:
        """Return per-team Elo diagnostics keyed by team_id."""
        return {
            team_id: {"elo": float(rating)}
            for team_id, rating in sorted(self._ratings.items())
        }
