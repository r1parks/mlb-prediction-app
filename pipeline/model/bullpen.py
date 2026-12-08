"""Team Bullpen Fielding-Independent (FIP/xFIP) matchup predictor.

Models each MLB club's relief pitching unit strictly from completed game
boxscores (`archive/boxscores_{year}.parquet`) using exponentially time-decayed
counting stats with Empirical Bayes shrinkage toward running league bullpen
averages (zero lookahead leakage):

  - K%  = (SO + prior_bf * lg_K) / (BF + prior_bf)
  - BB% = ((BB - IBB + HBP) + prior_bf * lg_BB) / (BF + prior_bf)
  - HR% = (1 - xfip_blend) * raw_HR% + xfip_blend * (air_outs% * lg_HR_per_AO)

Because bullpen performance is purely fielding-independent and applies equally
to near-term games and distant Monte Carlo future games, it adds orthogonal
relief-staff signal on top of run-margin SRS, boxscore wOBA/TTO SRS, and
individual starting pitcher FIP.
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
class BullpenFipParams:
    """Versioned hyperparameters for BullpenFipPredictor."""

    model_version: str = "bullpen-fip-v1"
    prior_bf: float = 900.0
    xfip_blend: float = 0.50
    half_life_days: float = 360.0
    season_carry: float = 0.70
    # Logistic weights on (home_bp - away_bp) rate differentials (fitted on 2018-2025 dev set).
    w_k: float = 10.801
    w_bb: float = 15.315
    w_hr: float = 34.661
    hfa_logit: float = 0.1292
    prob_epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if not self.model_version:
            raise ValueError("model_version must be non-empty")
        if not math.isfinite(self.prior_bf) or self.prior_bf <= 0.0:
            raise ValueError("prior_bf must be > 0")
        if not math.isfinite(self.xfip_blend) or not (0.0 <= self.xfip_blend <= 1.0):
            raise ValueError("xfip_blend must be within [0.0, 1.0]")
        if not math.isfinite(self.half_life_days) or self.half_life_days < 0.0:
            raise ValueError("half_life_days must be >= 0")
        if not math.isfinite(self.season_carry) or not (0.0 <= self.season_carry <= 1.0):
            raise ValueError("season_carry must be within [0.0, 1.0]")
        if not math.isfinite(self.hfa_logit):
            raise ValueError("hfa_logit must be finite")
        if not math.isfinite(self.prob_epsilon) or not (0.0 < self.prob_epsilon < 0.5):
            raise ValueError("prob_epsilon must be strictly within (0.0, 0.5)")


# Internal 5-element vector: [bf, so, bb_non_ibb_plus_hbp, hr, air_outs]
_DEFAULT_LG_BP_SEED = np.array([1000.0, 240.0, 95.0, 30.0, 310.0], dtype=np.float64)


class BullpenFipPredictor(IncrementalPredictor):
    """Exponentially-decayed Empirical Bayes team bullpen FIP/xFIP predictor."""

    def __init__(
        self,
        params: BullpenFipParams | None = None,
        *,
        boxscores: Mapping[int, GameBoxscore] | None = None,
    ) -> None:
        self.params = params if params is not None else BullpenFipParams()
        self.model_version = self.params.model_version
        self._boxscores: Mapping[int, GameBoxscore] = boxscores if boxscores is not None else {}
        self._reset_state()

    def set_boxscores(self, boxscores: Mapping[int, GameBoxscore]) -> None:
        """Attach completed-game boxscores lookup (accessed strictly during fit/partial_fit)."""
        self._boxscores = boxscores

    def _reset_state(self) -> None:
        self._bp_state: dict[int, np.ndarray] = {}
        self._bp_last_season: dict[int, int] = {}
        self._bp_last_ord: dict[int, int | None] = {}
        self._lg: np.ndarray = _DEFAULT_LG_BP_SEED.copy()
        self._last_season: int | None = None
        self._last_ord: int | None = None
        self._seen_game_pks: set[int] = set()

    def _decayed_vec(
        self,
        team_id: int,
        season: int | None,
        cur_ord: int | None,
        *,
        commit: bool,
    ) -> np.ndarray:
        st = self._bp_state.get(team_id)
        if st is None:
            return np.zeros(5, dtype=np.float64)

        ls = self._bp_last_season[team_id]
        lo = self._bp_last_ord[team_id]
        out = st

        if season is not None and season > ls:
            out = st * (self.params.season_carry ** (season - ls))
            if commit:
                self._bp_state[team_id] = out
                self._bp_last_season[team_id] = season
                self._bp_last_ord[team_id] = cur_ord
        elif (
            cur_ord is not None
            and lo is not None
            and cur_ord > lo
            and self.params.half_life_days > 0.0
        ):
            out = st * (0.5 ** ((cur_ord - lo) / self.params.half_life_days))
            if commit:
                self._bp_state[team_id] = out
                self._bp_last_ord[team_id] = cur_ord
        elif commit and cur_ord is not None and lo is None:
            self._bp_last_ord[team_id] = cur_ord

        return out

    def _advance_league_season(self, season: int) -> None:
        if self._last_season is None:
            self._last_season = season
            return
        if season > self._last_season:
            self._lg *= 0.5 ** (season - self._last_season)
            self._last_season = season

    def _rates_from_vec(self, st: np.ndarray) -> tuple[float, float, float]:
        p = self.params
        lb = max(float(self._lg[0]), 1.0)
        lk = float(self._lg[1]) / lb
        lbb = float(self._lg[2]) / lb
        lhr = float(self._lg[3]) / lb
        lao = float(self._lg[4]) / lb
        lhr_per_ao = float(self._lg[3]) / max(float(self._lg[4]), 1.0)

        bf = float(st[0])
        k_rate = (float(st[1]) + p.prior_bf * lk) / (bf + p.prior_bf)
        bb_rate = (float(st[2]) + p.prior_bf * lbb) / (bf + p.prior_bf)
        hr_raw = (float(st[3]) + p.prior_bf * lhr) / (bf + p.prior_bf)
        ao_rate = (float(st[4]) + p.prior_bf * lao) / (bf + p.prior_bf)
        hr_rate = (1.0 - p.xfip_blend) * hr_raw + p.xfip_blend * (ao_rate * lhr_per_ao)
        return (k_rate, bb_rate, hr_rate)

    def _bullpen_score(self, rates: tuple[float, float, float]) -> float:
        k_rate, bb_rate, hr_rate = rates
        p = self.params
        return p.w_k * k_rate - p.w_bb * bb_rate - p.w_hr * hr_rate

    def get_bullpen_rating(self, team_id: int, *, season: int | None = None) -> float:
        """Return log-odds bullpen quality score for `team_id` relative to league average."""
        eff_season = season if season is not None else self._last_season
        st = self._decayed_vec(team_id, eff_season, self._last_ord, commit=False)
        avg_score = self._bullpen_score(self._rates_from_vec(np.zeros(5, dtype=np.float64)))
        return self._bullpen_score(self._rates_from_vec(st)) - avg_score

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
            self._advance_league_season(g.season)
            self._last_ord = cur_ord
            self._seen_game_pks.add(g.game_pk)

            box = self._boxscores.get(g.game_pk)
            if box is None:
                continue

            for team_id, bf, so, bb, ibb, hbp, hr, ao in (
                (
                    g.home_team_id, box.home_bp_bf, box.home_bp_so,
                    box.home_bp_bb, box.home_bp_ibb, box.home_bp_hbp,
                    box.home_bp_hr, box.home_bp_air_outs,
                ),
                (
                    g.away_team_id, box.away_bp_bf, box.away_bp_so,
                    box.away_bp_bb, box.away_bp_ibb, box.away_bp_hbp,
                    box.away_bp_hr, box.away_bp_air_outs,
                ),
            ):
                if bf <= 0:
                    continue
                obs = np.array(
                    [bf, so, max(0, bb - ibb) + hbp, hr, ao],
                    dtype=np.float64,
                )
                prev = self._decayed_vec(team_id, g.season, cur_ord, commit=True)
                self._bp_state[team_id] = prev + obs
                self._bp_last_season[team_id] = g.season
                self._bp_last_ord[team_id] = cur_ord
                self._lg += obs

        if target_season is not None:
            self._advance_league_season(target_season)

    def predict_game(
        self,
        home_id: int,
        away_id: int,
        ctx: dict[str, Any] | None = None,
    ) -> float:
        neutral_site = bool(ctx.get("neutral_site", False)) if ctx else False
        season = int(ctx["season"]) if (ctx and ctx.get("season") is not None) else self._last_season

        cur_ord = self._last_ord
        if ctx:
            raw_dt = ctx.get("date") or ctx.get("game_datetime")
            if isinstance(raw_dt, str) and len(raw_dt) >= 10:
                try:
                    cur_ord = date.fromisoformat(raw_dt[:10]).toordinal()
                except ValueError:
                    pass

        st_h = self._decayed_vec(home_id, season, cur_ord, commit=False)
        st_a = self._decayed_vec(away_id, season, cur_ord, commit=False)
        score_diff = self._bullpen_score(self._rates_from_vec(st_h)) - self._bullpen_score(
            self._rates_from_vec(st_a)
        )
        hfa = 0.0 if neutral_site else self.params.hfa_logit
        z = max(-20.0, min(20.0, score_diff + hfa))
        prob = 1.0 / (1.0 + math.exp(-z))
        eps = self.params.prob_epsilon
        return min(max(prob, eps), 1.0 - eps)

    def get_team_metrics(self) -> dict[int, dict[str, float]]:
        avg_score = self._bullpen_score(self._rates_from_vec(np.zeros(5, dtype=np.float64)))
        out: dict[int, dict[str, float]] = {}
        for tid in sorted(self._bp_state.keys()):
            st = self._decayed_vec(tid, self._last_season, self._last_ord, commit=False)
            rates = self._rates_from_vec(st)
            out[tid] = {
                "bp_score": round(self._bullpen_score(rates) - avg_score, 4),
                "bp_k_pct": round(rates[0] * 100.0, 2),
                "bp_bb_pct": round(rates[1] * 100.0, 2),
            }
        return out
