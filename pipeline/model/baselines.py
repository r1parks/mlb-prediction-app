"""Naive reference baseline predictors for benchmarking MLB forecasting models.

Both baselines implement `IncrementalPredictor` with strict `as_of_date`
lookahead guards and idempotent `partial_fit` deduplication by `game_pk`:

1. `HomeFieldBaseline` (`baseline-home-v1`):
   Null model predicting the empirical home-team win rate learned strictly from
   completed regular-season games observed prior to the prediction date.
2. `WinRateLog5Baseline` (`baseline-log5-v1`):
   Current-season-only smoothed team win rate (`(wins + 1) / (wins + losses + 2)`)
   combined with Bill James's Log5 formula, resetting to 0-0 each new season.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from pipeline.games import chronological_key, game_winner_loser, is_completed_regular_game
from pipeline.ingest.normalize import Game
from pipeline.model.base import IncrementalPredictor

_PROB_EPS = 1e-6


def _clamp_prob(prob: float) -> float:
    return min(max(float(prob), _PROB_EPS), 1.0 - _PROB_EPS)


def _extract_prior_args(
    prior: dict[str, Any] | None,
) -> tuple[int | None, str | None]:
    if not prior:
        return None, None
    raw_target = prior.get("target_season")
    target_season = int(raw_target) if raw_target is not None else None
    raw_as_of = prior.get("as_of_date")
    as_of_date = str(raw_as_of) if raw_as_of is not None else None
    return target_season, as_of_date


def _validate_trainable_batch(
    games: Sequence[Game],
    *,
    as_of_date: str | None = None,
) -> list[Game]:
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
    return trainable


class HomeFieldBaseline(IncrementalPredictor):
    """Predicts the empirical home-team win probability learned from past games.

    Uses a mild Beta prior (`prior_home_wins / prior_games`, default `5.3 / 10.0`)
    so predictions start at `0.53` with zero history and smoothly converge to the
    observed empirical MLB home win rate without any lookahead leakage.
    """

    model_version = "baseline-home-v1"

    def __init__(
        self,
        *,
        prior_home_wins: float = 5.3,
        prior_games: float = 10.0,
    ) -> None:
        if prior_games <= 0.0 or not (0.0 < prior_home_wins < prior_games):
            raise ValueError("prior_games must be > 0 and 0 < prior_home_wins < prior_games")
        self._prior_home_wins = float(prior_home_wins)
        self._prior_games = float(prior_games)
        self._home_wins: int = 0
        self._total_games: int = 0
        self._seen_teams: set[int] = set()
        self._seen_game_pks: set[int] = set()

    @property
    def home_win_rate(self) -> float:
        return _clamp_prob(
            (self._home_wins + self._prior_home_wins)
            / (self._total_games + self._prior_games)
        )

    def fit(
        self,
        games: Sequence[Game],
        prior: dict[str, Any] | None = None,
    ) -> None:
        self._home_wins = 0
        self._total_games = 0
        self._seen_teams.clear()
        self._seen_game_pks.clear()
        target_season, as_of_date = _extract_prior_args(prior)
        self.partial_fit(games, target_season=target_season, as_of_date=as_of_date)

    def partial_fit(
        self,
        games: Sequence[Game],
        *,
        target_season: int | None = None,
        as_of_date: str | None = None,
    ) -> None:
        del target_season  # Empirical home win rate pools across seasons.
        trainable = _validate_trainable_batch(games, as_of_date=as_of_date)
        for g in trainable:
            if g.game_pk in self._seen_game_pks:
                continue
            winner_id, _ = game_winner_loser(g)
            assert g.home_team_id is not None and g.away_team_id is not None
            self._seen_game_pks.add(g.game_pk)
            self._seen_teams.add(g.home_team_id)
            self._seen_teams.add(g.away_team_id)
            self._total_games += 1
            if winner_id == g.home_team_id:
                self._home_wins += 1

    def predict_game(
        self,
        home_id: int,
        away_id: int,
        ctx: dict[str, Any] | None = None,
    ) -> float:
        del home_id, away_id, ctx
        return self.home_win_rate

    def get_team_metrics(self) -> dict[int, dict[str, float]]:
        rate = round(self.home_win_rate, 4)
        return {tid: {"home_win_rate": rate} for tid in sorted(self._seen_teams)}


class WinRateLog5Baseline(IncrementalPredictor):
    """Current-season-only smoothed win-rate predictor using Bill James's Log5.

    For each team in the active season:
        r = (wins + alpha) / (wins + losses + 2 * alpha)   # default alpha = 1.0 (+1 W, +1 L)

    Head-to-head home win probability (Log5, no home-field adjustment):
        p_home = (r_home * (1 - r_away)) / (r_home * (1 - r_away) + r_away * (1 - r_home))

    Resets all team W-L records to 0-0 at each new season boundary.
    """

    model_version = "baseline-log5-v1"

    def __init__(self, *, alpha: float = 1.0) -> None:
        if alpha <= 0.0:
            raise ValueError("Laplace smoothing parameter alpha must be strictly positive.")
        self._alpha = float(alpha)
        self._current_season: int | None = None
        self._wins: dict[int, int] = defaultdict(int)
        self._losses: dict[int, int] = defaultdict(int)
        self._seen_teams: set[int] = set()
        self._seen_game_pks: set[int] = set()

    def _reset_for_season(self, season: int) -> None:
        self._current_season = season
        self._wins.clear()
        self._losses.clear()

    def smoothed_win_rate(self, team_id: int, *, season: int | None = None) -> float:
        if season is not None and self._current_season is not None and season > self._current_season:
            return 0.5
        w = self._wins.get(team_id, 0)
        l = self._losses.get(team_id, 0)
        return (w + self._alpha) / (w + l + 2.0 * self._alpha)

    def fit(
        self,
        games: Sequence[Game],
        prior: dict[str, Any] | None = None,
    ) -> None:
        self._current_season = None
        self._wins.clear()
        self._losses.clear()
        self._seen_teams.clear()
        self._seen_game_pks.clear()
        target_season, as_of_date = _extract_prior_args(prior)
        self.partial_fit(games, target_season=target_season, as_of_date=as_of_date)

    def partial_fit(
        self,
        games: Sequence[Game],
        *,
        target_season: int | None = None,
        as_of_date: str | None = None,
    ) -> None:
        trainable = _validate_trainable_batch(games, as_of_date=as_of_date)
        for g in trainable:
            if g.game_pk in self._seen_game_pks:
                continue
            if self._current_season is None or g.season > self._current_season:
                self._reset_for_season(g.season)
            elif g.season < self._current_season:
                # Ignore out-of-order games from earlier seasons; this baseline is current-season only.
                self._seen_game_pks.add(g.game_pk)
                continue

            winner_id, loser_id = game_winner_loser(g)
            assert g.home_team_id is not None and g.away_team_id is not None
            self._seen_game_pks.add(g.game_pk)
            self._seen_teams.add(g.home_team_id)
            self._seen_teams.add(g.away_team_id)
            self._wins[winner_id] += 1
            self._losses[loser_id] += 1

        if target_season is not None and (
            self._current_season is None or target_season > self._current_season
        ):
            self._reset_for_season(target_season)

    def predict_game(
        self,
        home_id: int,
        away_id: int,
        ctx: dict[str, Any] | None = None,
    ) -> float:
        season: int | None = None
        if ctx and ctx.get("season") is not None:
            season = int(ctx["season"])

        r_h = self.smoothed_win_rate(home_id, season=season)
        r_a = self.smoothed_win_rate(away_id, season=season)
        num = r_h * (1.0 - r_a)
        den = num + r_a * (1.0 - r_h)
        if den <= 0.0:
            return 0.5
        return _clamp_prob(num / den)

    def get_team_metrics(self) -> dict[int, dict[str, float]]:
        return {
            tid: {
                "smoothed_win_rate": round(self.smoothed_win_rate(tid), 4),
                "season_wins": float(self._wins.get(tid, 0)),
                "season_losses": float(self._losses.get(tid, 0)),
            }
            for tid in sorted(self._seen_teams)
        }
