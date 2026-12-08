"""Park-cancelled, opponent-adjusted Boxscore SRS predictor (wOBA + TTO).

Models each completed regular-season game's single-game offensive/pitching
quality differential from `archive/boxscores_{year}.parquet`:

    wOBA  = (0.69*uBB + 0.72*HBP + 0.89*1B + 1.27*2B + 1.62*3B + 2.10*HR)
            / (AB + uBB + SF + HBP)
    TTO   = (1.40*HR + 0.33*(uBB + HBP) - 0.22*SO) / PA

    y_g   = (1 - tto_weight) * clip(wOBA_home - wOBA_away, ±woba_diff_cap)
          + tto_weight       * clip(TTO_home  - TTO_away,  ±tto_diff_cap)
          ≈ hfa_box + s_home - s_away

Taking the within-game home-minus-away differential cancels out ballpark
effects (e.g., Coors Field vs. T-Mobile Park) identically in every game, and
solving the exponentially time-decayed Ridge normal equations adjusts jointly
for opponent strength of schedule — without using runs scored or win/loss
outcomes directly.

Implements `IncrementalPredictor` with `set_boxscores`, strict `as_of_date`
lookahead guards, and idempotent `partial_fit` deduplication by `game_pk`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

from pipeline.games import chronological_key, is_completed_regular_game
from pipeline.ingest.boxscores import GameBoxscore
from pipeline.ingest.normalize import Game
from pipeline.model.base import IncrementalPredictor


@dataclass(frozen=True)
class BoxscoreSrsParams:
    """Versioned hyperparameters for BoxscoreSrsPredictor."""

    model_version: str = "box-srs-v1"
    ridge_lambda: float = 110.0
    hfa_ridge: float = 1.0
    half_life_days: float = 90.0
    season_carry: float = 0.60
    tto_weight: float = 0.35
    woba_diff_cap: float = 0.45
    tto_diff_cap: float = 0.35
    logit_scale: float = 28.782
    hfa_logit: float = 0.1305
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
        if not math.isfinite(self.tto_weight) or not (0.0 <= self.tto_weight <= 1.0):
            raise ValueError("tto_weight must be within [0.0, 1.0]")
        if not math.isfinite(self.woba_diff_cap) or self.woba_diff_cap <= 0.0:
            raise ValueError("woba_diff_cap must be > 0")
        if not math.isfinite(self.tto_diff_cap) or self.tto_diff_cap <= 0.0:
            raise ValueError("tto_diff_cap must be > 0")
        if not math.isfinite(self.logit_scale) or self.logit_scale <= 0.0:
            raise ValueError("logit_scale must be > 0")
        if not math.isfinite(self.hfa_logit):
            raise ValueError("hfa_logit must be finite")
        if not math.isfinite(self.prob_epsilon) or not (0.0 < self.prob_epsilon < 0.5):
            raise ValueError("prob_epsilon must be strictly within (0.0, 0.5)")


def _side_woba_and_tto(
    *,
    pa: int,
    ab: int,
    h: int,
    b2: int,
    b3: int,
    hr: int,
    bb: int,
    ibb: int,
    hbp: int,
    so: int,
    sf: int,
) -> tuple[float, float]:
    ubb = max(0, bb - ibb)
    singles = max(0, h - b2 - b3 - hr)
    woba_num = (
        0.69 * ubb
        + 0.72 * hbp
        + 0.89 * singles
        + 1.27 * b2
        + 1.62 * b3
        + 2.10 * hr
    )
    woba_den = max(1, ab + ubb + sf + hbp)
    woba = woba_num / float(woba_den)

    eff_pa = max(1, pa if pa > 0 else ab + bb + hbp + sf)
    tto = (1.40 * hr + 0.33 * (ubb + hbp) - 0.22 * so) / float(eff_pa)
    return woba, tto


class BoxscoreSrsPredictor(IncrementalPredictor):
    """Park-cancelled, opponent-adjusted wOBA + TTO Ridge SRS predictor."""

    def __init__(
        self,
        params: BoxscoreSrsParams | None = None,
        *,
        boxscores: Mapping[int, GameBoxscore] | None = None,
    ) -> None:
        self.params = params if params is not None else BoxscoreSrsParams()
        self.model_version = self.params.model_version
        self._boxscores: Mapping[int, GameBoxscore] = boxscores if boxscores is not None else {}
        self._reset_state()

    def set_boxscores(self, boxscores: Mapping[int, GameBoxscore]) -> None:
        """Attach completed-game boxscores lookup (accessed strictly during fit/partial_fit)."""
        self._boxscores = boxscores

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
        """Return current park-cancelled boxscore SRS rating (0.0 = league average)."""
        return self._solve_ratings().get(team_id, 0.0)

    def _target_differential(self, box: GameBoxscore) -> float | None:
        if box.home_bat_pa <= 0 and box.home_bat_ab <= 0:
            return None
        if box.away_bat_pa <= 0 and box.away_bat_ab <= 0:
            return None

        woba_h, tto_h = _side_woba_and_tto(
            pa=box.home_bat_pa,
            ab=box.home_bat_ab,
            h=box.home_bat_h,
            b2=box.home_bat_2b,
            b3=box.home_bat_3b,
            hr=box.home_bat_hr,
            bb=box.home_bat_bb,
            ibb=box.home_bat_ibb,
            hbp=box.home_bat_hbp,
            so=box.home_bat_so,
            sf=box.home_bat_sf,
        )
        woba_a, tto_a = _side_woba_and_tto(
            pa=box.away_bat_pa,
            ab=box.away_bat_ab,
            h=box.away_bat_h,
            b2=box.away_bat_2b,
            b3=box.away_bat_3b,
            hr=box.away_bat_hr,
            bb=box.away_bat_bb,
            ibb=box.away_bat_ibb,
            hbp=box.away_bat_hbp,
            so=box.away_bat_so,
            sf=box.away_bat_sf,
        )
        woba_diff = max(-self.params.woba_diff_cap, min(self.params.woba_diff_cap, woba_h - woba_a))
        tto_diff = max(-self.params.tto_diff_cap, min(self.params.tto_diff_cap, tto_h - tto_a))
        w = self.params.tto_weight
        return (1.0 - w) * woba_diff + w * tto_diff

    def fit(
        self,
        games: Sequence[Game],
        prior: dict[str, Any] | None = None,
    ) -> None:
        self._reset_state()
        target_season: int | None = None
        as_of_date: str | None = None
        if prior:
            if prior.get("boxscores") is not None:
                self.set_boxscores(prior["boxscores"])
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
            self._seen_game_pks.add(g.game_pk)

            box = self._boxscores.get(g.game_pk)
            if box is None:
                continue
            target = self._target_differential(box)
            if target is None:
                continue

            hi = self._ensure_team(g.home_team_id)
            ai = self._ensure_team(g.away_team_id)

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
            tid: {"box_srs": round(val * 1000.0, 2)}
            for tid, val in sorted(ratings.items())
        }
