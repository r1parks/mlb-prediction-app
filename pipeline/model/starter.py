"""Starting pitcher Fielding-Independent (FIP/xFIP + GB%) matchup predictor.

Models individual starting pitcher skill strictly from completed game boxscores
(`archive/boxscores_{year}.parquet`) using Empirical Bayes shrinkage toward
running league averages (zero lookahead leakage):

  - K%    = (SO + prior_k_bb * lg_K) / (BF + prior_k_bb)
  - BB%   = ((BB - IBB + HBP) + prior_k_bb * lg_BB) / (BF + prior_k_bb)
  - HR%   = (1 - xfip_blend) * raw_HR% + xfip_blend * (air_outs% * lg_HR_per_AO)
  - GB%   = (GO + prior_k_bb * lg_GB) / (GO + AO + prior_k_bb * lg_BIP_outs)

At prediction time (`predict_game`), reads strictly pre-game probable pitcher
IDs from `ctx["home_starter_id"]` / `ctx["away_starter_id"]`. When starter IDs
are unavailable (e.g., future games >3 days out in Monte Carlo season sims),
gracefully falls back to each team's exponentially-decayed rotation average.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pipeline.games import chronological_key, is_completed_regular_game
from pipeline.ingest.boxscores import GameBoxscore
from pipeline.ingest.normalize import Game
from pipeline.model.base import IncrementalPredictor


@dataclass(frozen=True)
class StarterPitcherParams:
    """Versioned hyperparameters for StarterPitcherPredictor."""

    model_version: str = "starter-fip-v1"
    prior_k_bb: float = 220.0
    prior_hr: float = 330.0
    xfip_blend: float = 0.50
    season_carry: float = 0.65
    team_rot_decay: float = 0.992
    # Logistic weights on (home_sp - away_sp) rate differentials (fitted on 2018-2025 dev set).
    w_k: float = 4.801
    w_bb: float = 5.995
    w_hr: float = 15.550
    w_gb: float = 0.378
    hfa_logit: float = 0.128
    prob_epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if not self.model_version:
            raise ValueError("model_version must be non-empty")
        if self.prior_k_bb <= 0.0 or self.prior_hr <= 0.0:
            raise ValueError("BF priors must be > 0")
        if not (0.0 <= self.xfip_blend <= 1.0):
            raise ValueError("xfip_blend must be within [0.0, 1.0]")
        if not (0.0 <= self.season_carry <= 1.0):
            raise ValueError("season_carry must be within [0.0, 1.0]")
        if not (0.0 < self.prob_epsilon < 0.5):
            raise ValueError("prob_epsilon must be strictly within (0.0, 0.5)")


# Internal 6-element vector: [bf, so, bb_non_ibb_plus_hbp, hr, air_outs, ground_outs]
_DEFAULT_LG_SEED = np.array([1000.0, 225.0, 90.0, 32.0, 320.0, 300.0], dtype=np.float64)


class StarterPitcherPredictor(IncrementalPredictor):
    """Individual starting pitcher FIP/xFIP + GB% matchup predictor."""

    def __init__(
        self,
        params: StarterPitcherParams | None = None,
        *,
        boxscores: Mapping[int, GameBoxscore] | None = None,
    ) -> None:
        self.params = params if params is not None else StarterPitcherParams()
        self.model_version = self.params.model_version
        self._boxscores: Mapping[int, GameBoxscore] = boxscores if boxscores is not None else {}
        self._reset_state()

    def set_boxscores(self, boxscores: Mapping[int, GameBoxscore]) -> None:
        """Attach completed-game boxscores lookup (accessed strictly during fit/partial_fit)."""
        self._boxscores = boxscores

    def _reset_state(self) -> None:
        self._sp_state: dict[int, np.ndarray] = {}
        self._sp_last_season: dict[int, int] = {}
        self._rot_state: dict[int, np.ndarray] = {}
        self._rot_last_season: dict[int, int] = {}
        self._lg: np.ndarray = _DEFAULT_LG_SEED.copy()
        self._last_season: int | None = None
        self._seen_game_pks: set[int] = set()

    def _decay_entity(
        self,
        store: dict[int, np.ndarray],
        last_season_map: dict[int, int],
        entity_id: int,
        season: int | None,
        *,
        commit: bool = True,
    ) -> np.ndarray:
        st = store.get(entity_id)
        if st is None:
            return np.zeros(6, dtype=np.float64)
        if season is not None:
            ls = last_season_map[entity_id]
            if season > ls:
                st = st * (self.params.season_carry ** (season - ls))
                if commit:
                    store[entity_id] = st
                    last_season_map[entity_id] = season
        return st

    def _advance_league_season(self, season: int) -> None:
        if self._last_season is None:
            self._last_season = season
            return
        if season > self._last_season:
            self._lg *= 0.5 ** (season - self._last_season)
            self._last_season = season

    def _rates_from_vec(self, st: np.ndarray) -> tuple[float, float, float, float]:
        p = self.params
        lb = max(float(self._lg[0]), 1.0)
        lk = float(self._lg[1]) / lb
        lbb = float(self._lg[2]) / lb
        lhr = float(self._lg[3]) / lb
        lao = float(self._lg[4]) / lb
        lgo = float(self._lg[5]) / lb
        lhr_per_ao = float(self._lg[3]) / max(float(self._lg[4]), 1.0)

        bf = float(st[0])
        k_rate = (float(st[1]) + p.prior_k_bb * lk) / (bf + p.prior_k_bb)
        bb_rate = (float(st[2]) + p.prior_k_bb * lbb) / (bf + p.prior_k_bb)
        hr_raw = (float(st[3]) + p.prior_hr * lhr) / (bf + p.prior_hr)
        ao_rate = (float(st[4]) + p.prior_k_bb * lao) / (bf + p.prior_k_bb)
        hr_rate = (1.0 - p.xfip_blend) * hr_raw + p.xfip_blend * (ao_rate * lhr_per_ao)
        gb_rate = (float(st[5]) + p.prior_k_bb * lgo) / (
            float(st[4]) + float(st[5]) + p.prior_k_bb * (lao + lgo)
        )
        return (k_rate, bb_rate, hr_rate, gb_rate)

    def _pitcher_score(self, rates: tuple[float, float, float, float]) -> float:
        k_rate, bb_rate, hr_rate, gb_rate = rates
        p = self.params
        return (
            p.w_k * k_rate
            - p.w_bb * bb_rate
            - p.w_hr * hr_rate
            + p.w_gb * gb_rate
        )

    def get_pitcher_rating(self, pitcher_id: int, *, season: int | None = None) -> float:
        """Return log-odds quality score for `pitcher_id` relative to league average (0.0 = avg)."""
        eff_season = season if season is not None else self._last_season
        st = self._decay_entity(
            self._sp_state, self._sp_last_season, pitcher_id, eff_season, commit=False
        )
        avg_score = self._pitcher_score(self._rates_from_vec(np.zeros(6, dtype=np.float64)))
        return self._pitcher_score(self._rates_from_vec(st)) - avg_score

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
            self._advance_league_season(g.season)
            self._seen_game_pks.add(g.game_pk)

            box = self._boxscores.get(g.game_pk)
            if box is None:
                continue
            assert g.home_team_id is not None and g.away_team_id is not None

            for team_id, sp_id, bf, so, bb, ibb, hbp, hr, ao, go in (
                (
                    g.home_team_id, box.home_sp_id, box.home_sp_bf, box.home_sp_so,
                    box.home_sp_bb, box.home_sp_ibb, box.home_sp_hbp, box.home_sp_hr,
                    box.home_sp_air_outs, box.home_sp_ground_outs,
                ),
                (
                    g.away_team_id, box.away_sp_id, box.away_sp_bf, box.away_sp_so,
                    box.away_sp_bb, box.away_sp_ibb, box.away_sp_hbp, box.away_sp_hr,
                    box.away_sp_air_outs, box.away_sp_ground_outs,
                ),
            ):
                if bf <= 0:
                    continue
                obs = np.array(
                    [bf, so, max(0, bb - ibb) + hbp, hr, ao, go],
                    dtype=np.float64,
                )
                if sp_id is not None:
                    prev_sp = self._decay_entity(self._sp_state, self._sp_last_season, sp_id, g.season)
                    self._sp_state[sp_id] = prev_sp + obs
                    self._sp_last_season[sp_id] = g.season

                prev_rot = self._decay_entity(self._rot_state, self._rot_last_season, team_id, g.season)
                self._rot_state[team_id] = prev_rot * self.params.team_rot_decay + obs
                self._rot_last_season[team_id] = g.season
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
        home_sp = int(ctx["home_starter_id"]) if (ctx and ctx.get("home_starter_id") is not None) else None
        away_sp = int(ctx["away_starter_id"]) if (ctx and ctx.get("away_starter_id") is not None) else None

        st_h = (
            self._decay_entity(self._sp_state, self._sp_last_season, home_sp, season, commit=False)
            if home_sp is not None
            else self._decay_entity(self._rot_state, self._rot_last_season, home_id, season, commit=False)
        )
        st_a = (
            self._decay_entity(self._sp_state, self._sp_last_season, away_sp, season, commit=False)
            if away_sp is not None
            else self._decay_entity(self._rot_state, self._rot_last_season, away_id, season, commit=False)
        )

        score_diff = self._pitcher_score(self._rates_from_vec(st_h)) - self._pitcher_score(
            self._rates_from_vec(st_a)
        )
        hfa = 0.0 if neutral_site else self.params.hfa_logit
        z = max(-20.0, min(20.0, score_diff + hfa))
        prob = 1.0 / (1.0 + math.exp(-z))
        eps = self.params.prob_epsilon
        return min(max(prob, eps), 1.0 - eps)

    def get_team_metrics(self) -> dict[int, dict[str, float]]:
        avg_score = self._pitcher_score(self._rates_from_vec(np.zeros(6, dtype=np.float64)))
        out: dict[int, dict[str, float]] = {}
        for tid in sorted(self._rot_state.keys()):
            st = self._decay_entity(
                self._rot_state, self._rot_last_season, tid, self._last_season, commit=False
            )
            rates = self._rates_from_vec(st)
            out[tid] = {
                "rot_score": round(self._pitcher_score(rates) - avg_score, 4),
                "rot_k_pct": round(rates[0] * 100.0, 2),
                "rot_bb_pct": round(rates[1] * 100.0, 2),
            }
        return out
