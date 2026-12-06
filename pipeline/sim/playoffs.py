"""Exact postseason series DP, precomputed 30x30 matrices, and live MLB bracket DP.

Implements Section 5 of the Technical Design Document:
- Rigid MLB 12-team bracket without reseeding:
  - Wild Card Series (F, Bo3, higher seed hosts all 3: [0, 0, 0]): 4v5, 3v6
  - Division Series (D, Bo5, 2-2-1: [0, 0, 1, 1, 0]): 1 vs 4/5 winner, 2 vs 3/6 winner
  - LCS (L, Bo7, 2-3-2: [0, 0, 1, 1, 1, 0, 0]): higher seed hosts
  - World Series (W, Bo7, 2-3-2: [0, 0, 1, 1, 1, 0, 0]): superior record hosts
- Single O(g^2) DP routine `series_win_prob` evaluates any series from any in-progress
  score state `(w_a, w_b)` over the remaining venue sequence.
- During regular season, precomputes 30x30 Bo3/Bo5/Bo7 matrices once before Monte Carlo.
- During postseason, reads actual bracket matchups, seeds, and active `(w_a, w_b)` scores
  strictly from MLB's `F,D,L,W` schedule (with zero lookahead leakage on backfills).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from pipeline.games import game_winner_loser
from pipeline.ingest.normalize import Game, Team
from pipeline.model.base import Predictor
from pipeline.sim.tiebreakers import (
    SeasonTiebreakStats,
    rank_by_record_with_tiebreakers,
    resolve_league_bracket,
    ws_al_has_home_field,
)
from pipeline.state import DerivedStandings, GamePartition

# 0 = team_a hosts, 1 = team_b hosts
HOST_PATTERN_BO3: tuple[int, ...] = (0, 0, 0)
HOST_PATTERN_BO5: tuple[int, ...] = (0, 0, 1, 1, 0)
HOST_PATTERN_BO7: tuple[int, ...] = (0, 0, 1, 1, 1, 0, 0)


def series_win_prob(
    p_a_home: float,
    p_a_away: float,
    host_pattern: Sequence[int],
    w_a: int = 0,
    w_b: int = 0,
) -> float:
    """Exact O(g^2) DP returning P(team_a wins series) from score state `(w_a, w_b)`.

    Args:
        p_a_home: Single-game P(team_a beats team_b when team_a hosts).
        p_a_away: Single-game P(team_a beats team_b when team_b hosts).
        host_pattern: Sequence of 0 (team_a hosts) or 1 (team_b hosts) of odd length 2k-1.
        w_a: Games already won by team_a in this series.
        w_b: Games already won by team_b in this series.
    """
    n_games = len(host_pattern)
    if n_games == 0 or n_games % 2 == 0:
        raise ValueError(f"host_pattern must have odd positive length, got {n_games}")
    wins_needed = n_games // 2 + 1

    if w_a < 0 or w_b < 0 or w_a > wins_needed or w_b > wins_needed:
        raise ValueError(f"Invalid series score ({w_a}, {w_b}) for best-of-{n_games}")
    if w_a == wins_needed and w_b == wins_needed:
        raise ValueError(f"Both teams cannot have clinched ({w_a}, {w_b})")
    if w_a == wins_needed:
        return 1.0
    if w_b == wins_needed:
        return 0.0

    # dp[i][j] = P(team_a clinches from score (i, j))
    dp = [[0.0] * (wins_needed + 1) for _ in range(wins_needed + 1)]
    for j in range(wins_needed):
        dp[wins_needed][j] = 1.0

    for i in range(wins_needed - 1, w_a - 1, -1):
        for j in range(wins_needed - 1, w_b - 1, -1):
            game_idx = i + j
            host = host_pattern[game_idx]
            if host not in (0, 1):
                raise ValueError(f"Invalid host indicator {host!r} in host_pattern")
            p_win = p_a_home if host == 0 else p_a_away
            dp[i][j] = p_win * dp[i + 1][j] + (1.0 - p_win) * dp[i][j + 1]

    return dp[w_a][w_b]


def series_win_prob_from_predictor(
    predictor: Predictor,
    team_a: int,
    team_b: int,
    host_pattern: Sequence[int],
    w_a: int = 0,
    w_b: int = 0,
) -> float:
    """Compute exact series win probability for `team_a` over `team_b` using a Predictor."""
    p_a_home = predictor.predict_game(team_a, team_b)
    p_a_away = 1.0 - predictor.predict_game(team_b, team_a)
    return series_win_prob(p_a_home, p_a_away, host_pattern, w_a=w_a, w_b=w_b)


@dataclass(frozen=True)
class PlayoffMatrices:
    """Precomputed NxN single-game and Bo3/Bo5/Bo7 series win-probability matrices."""

    team_ids: tuple[int, ...]
    id_to_idx: dict[int, int]
    p_home: np.ndarray  # [i, j] = P(i beats j at i's home)
    bo3: np.ndarray     # [i, j] = P(i beats j in Bo3, i hosts all 3)
    bo5: np.ndarray     # [i, j] = P(i beats j in Bo5, i hosts 2-2-1)
    bo7: np.ndarray     # [i, j] = P(i beats j in Bo7, i hosts 2-3-2)

    def series_prob(
        self,
        team_a: int,
        team_b: int,
        host_pattern: Sequence[int],
        w_a: int = 0,
        w_b: int = 0,
    ) -> float:
        i = self.id_to_idx[team_a]
        j = self.id_to_idx[team_b]
        if w_a == 0 and w_b == 0:
            if tuple(host_pattern) == HOST_PATTERN_BO3:
                return float(self.bo3[i, j])
            if tuple(host_pattern) == HOST_PATTERN_BO5:
                return float(self.bo5[i, j])
            if tuple(host_pattern) == HOST_PATTERN_BO7:
                return float(self.bo7[i, j])
        p_a_home = float(self.p_home[i, j])
        p_a_away = 1.0 - float(self.p_home[j, i])
        return series_win_prob(p_a_home, p_a_away, host_pattern, w_a=w_a, w_b=w_b)


def precompute_playoff_matrices(
    team_ids: Sequence[int],
    predictor: Predictor,
) -> PlayoffMatrices:
    """Precompute 30x30 single-game and Bo3/Bo5/Bo7 matrices once before Monte Carlo."""
    ordered_ids = tuple(team_ids)
    n = len(ordered_ids)
    id_to_idx = {tid: idx for idx, tid in enumerate(ordered_ids)}

    p_home = np.full((n, n), 0.5, dtype=np.float64)
    for i, tid_i in enumerate(ordered_ids):
        for j, tid_j in enumerate(ordered_ids):
            if i != j:
                p_home[i, j] = predictor.predict_game(tid_i, tid_j)

    bo3 = np.full((n, n), 0.5, dtype=np.float64)
    bo5 = np.full((n, n), 0.5, dtype=np.float64)
    bo7 = np.full((n, n), 0.5, dtype=np.float64)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            p_h = float(p_home[i, j])
            p_a = 1.0 - float(p_home[j, i])
            bo3[i, j] = series_win_prob(p_h, p_a, HOST_PATTERN_BO3)
            bo5[i, j] = series_win_prob(p_h, p_a, HOST_PATTERN_BO5)
            bo7[i, j] = series_win_prob(p_h, p_a, HOST_PATTERN_BO7)

    return PlayoffMatrices(
        team_ids=ordered_ids,
        id_to_idx=id_to_idx,
        p_home=p_home,
        bo3=bo3,
        bo5=bo5,
        bo7=bo7,
    )


def _league_pennant_probs_idx(
    seeds_idx: tuple[int, int, int, int, int, int],
    bo3: np.ndarray,
    bo5: np.ndarray,
    bo7: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    """Exact league pennant probabilities for Seeds 1..6 (indexed into PlayoffMatrices)."""
    s1, s2, s3, s4, s5, s6 = seeds_idx

    # Wild Card Series (Bo3, higher seed hosts all 3)
    p_wc4 = float(bo3[s4, s5])
    p_wc5 = 1.0 - p_wc4
    p_wc3 = float(bo3[s3, s6])
    p_wc6 = 1.0 - p_wc3

    # Division Series (Bo5, 2-2-1, Bye seeds 1 & 2 host)
    p_1_over_4 = float(bo5[s1, s4])
    p_1_over_5 = float(bo5[s1, s5])
    p_ds1_1 = p_wc4 * p_1_over_4 + p_wc5 * p_1_over_5
    p_ds1_4 = p_wc4 * (1.0 - p_1_over_4)
    p_ds1_5 = p_wc5 * (1.0 - p_1_over_5)

    p_2_over_3 = float(bo5[s2, s3])
    p_2_over_6 = float(bo5[s2, s6])
    p_ds2_2 = p_wc3 * p_2_over_3 + p_wc6 * p_2_over_6
    p_ds2_3 = p_wc3 * (1.0 - p_2_over_3)
    p_ds2_6 = p_wc6 * (1.0 - p_2_over_6)

    # LCS (Bo7, 2-3-2, smaller seed number hosts)
    top_half = ((0, s1, 1, p_ds1_1), (3, s4, 4, p_ds1_4), (4, s5, 5, p_ds1_5))
    bot_half = ((1, s2, 2, p_ds2_2), (2, s3, 3, p_ds2_3), (5, s6, 6, p_ds2_6))

    pennant = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    for slot_x, idx_x, seed_x, prob_x in top_half:
        for slot_y, idx_y, seed_y, prob_y in bot_half:
            joint = prob_x * prob_y
            if seed_x < seed_y:
                p_x_wins = float(bo7[idx_x, idx_y])
            else:
                p_x_wins = 1.0 - float(bo7[idx_y, idx_x])
            pennant[slot_x] += joint * p_x_wins
            pennant[slot_y] += joint * (1.0 - p_x_wins)

    return (pennant[0], pennant[1], pennant[2], pennant[3], pennant[4], pennant[5])


def evaluate_bracket_ws_probs(
    al_seeds: tuple[int, int, int, int, int, int],
    nl_seeds: tuple[int, int, int, int, int, int],
    matrices: PlayoffMatrices,
    al_hosts_ws_fn: Callable[[int, int], bool],
) -> dict[int, float]:
    """Exact World Series probabilities for a full 12-team MLB bracket (all series 0-0)."""
    al_idx = tuple(matrices.id_to_idx[tid] for tid in al_seeds)
    nl_idx = tuple(matrices.id_to_idx[tid] for tid in nl_seeds)
    assert len(al_idx) == 6 and len(nl_idx) == 6

    al_pennant = _league_pennant_probs_idx(al_idx, matrices.bo3, matrices.bo5, matrices.bo7)
    nl_pennant = _league_pennant_probs_idx(nl_idx, matrices.bo3, matrices.bo5, matrices.bo7)

    ws_probs: dict[int, float] = {tid: 0.0 for tid in al_seeds + nl_seeds}
    bo7 = matrices.bo7

    for i, al_tid in enumerate(al_seeds):
        p_al = al_pennant[i]
        idx_al = al_idx[i]
        for j, nl_tid in enumerate(nl_seeds):
            p_nl = nl_pennant[j]
            idx_nl = nl_idx[j]
            joint = p_al * p_nl
            if al_hosts_ws_fn(al_tid, nl_tid):
                p_al_wins = float(bo7[idx_al, idx_nl])
            else:
                p_al_wins = 1.0 - float(bo7[idx_nl, idx_al])
            ws_probs[al_tid] += joint * p_al_wins
            ws_probs[nl_tid] += joint * (1.0 - p_al_wins)

    return ws_probs


def accumulate_bracket_ws_probs_idx(
    al_idx: tuple[int, int, int, int, int, int],
    nl_idx: tuple[int, int, int, int, int, int],
    matrices: PlayoffMatrices,
    al_hosts_ws_idx_fn: Callable[[int, int], bool],
    ws_prob_sums: np.ndarray,
) -> None:
    """In-place zero-allocation World Series DP accumulation using 0..29 team indices."""
    bo3 = matrices.bo3
    bo5 = matrices.bo5
    bo7 = matrices.bo7

    al_pennant = _league_pennant_probs_idx(al_idx, bo3, bo5, bo7)
    nl_pennant = _league_pennant_probs_idx(nl_idx, bo3, bo5, bo7)

    for i in range(6):
        p_al = al_pennant[i]
        idx_al = al_idx[i]
        for j in range(6):
            p_nl = nl_pennant[j]
            idx_nl = nl_idx[j]
            joint = p_al * p_nl
            if al_hosts_ws_idx_fn(idx_al, idx_nl):
                p_al_wins = float(bo7[idx_al, idx_nl])
            else:
                p_al_wins = 1.0 - float(bo7[idx_nl, idx_al])
            ws_prob_sums[idx_al] += joint * p_al_wins
            ws_prob_sums[idx_nl] += joint * (1.0 - p_al_wins)


@dataclass(frozen=True)
class LivePostseasonResult:
    """Exact postseason outputs derived from MLB's actual F,D,L,W bracket & series scores."""

    al_seeds: tuple[int, int, int, int, int, int]
    nl_seeds: tuple[int, int, int, int, int, int]
    div_probs: dict[int, float]
    playoff_probs: dict[int, float]
    ws_probs: dict[int, float]


def _series_wins_by_round(
    completed_postseason: Sequence[Game],
) -> dict[tuple[str, frozenset[int]], dict[int, int]]:
    """Tally completed postseason wins per (game_type, {team_a, team_b}) before as_of."""
    scores: dict[tuple[str, frozenset[int]], dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for game in completed_postseason:
        winner_id, loser_id = game_winner_loser(game)
        pair = frozenset({winner_id, loser_id})
        key = (game.game_type, pair)
        scores[key][winner_id] += 1
        scores[key].setdefault(loser_id, 0)
    return scores


def _first_game_hosts_by_round(
    all_postseason: Sequence[Game],
) -> dict[tuple[str, frozenset[int]], tuple[int, int]]:
    """Map (game_type, {team_a, team_b}) -> (game1_home_id, game1_away_id) from schedule."""
    ordered = sorted(all_postseason, key=lambda g: (g.date, g.game_datetime, g.game_number, g.game_pk))
    hosts: dict[tuple[str, frozenset[int]], tuple[int, int]] = {}
    for game in ordered:
        if game.home_team_id is None or game.away_team_id is None:
            continue
        pair = frozenset({game.home_team_id, game.away_team_id})
        key = (game.game_type, pair)
        if key not in hosts:
            hosts[key] = (game.home_team_id, game.away_team_id)
    return hosts


def _extract_league_seeds_from_schedule(
    league: str,
    teams_by_id: dict[int, Team],
    all_postseason: Sequence[Game],
    stats: SeasonTiebreakStats,
    rng: np.random.Generator,
) -> tuple[int, int, int, int, int, int]:
    """Extract actual Seeds 1-6 for one league from MLB's F & D schedule without lookahead.

    Uses MLB's scheduled Wild Card matchups (F) and Division Series hosts (D), which are
    fixed before October 1. Falls back to 3-stage standings tiebreakers if the F schedule
    has not been populated yet.
    """
    league_divisions: dict[str, list[int]] = defaultdict(list)
    for tid, team in teams_by_id.items():
        if team.league == league:
            league_divisions[team.division].append(tid)

    fallback_seeds = resolve_league_bracket(league_divisions, stats, rng)

    # Identify actual Wild Card matchups (F) for this league (ordered earliest game first).
    ordered_f = sorted(
        (
            g
            for g in all_postseason
            if g.game_type == "F"
            and g.home_team_id in teams_by_id
            and g.away_team_id in teams_by_id
            and teams_by_id[g.home_team_id].league == league
        ),
        key=lambda g: (g.date, g.game_datetime, g.game_number, g.game_pk),
    )
    wc_pairs: list[tuple[int, int]] = []
    seen_wc: set[frozenset[int]] = set()
    for g in ordered_f:
        assert g.home_team_id is not None and g.away_team_id is not None
        pair = frozenset({g.home_team_id, g.away_team_id})
        if pair not in seen_wc:
            seen_wc.add(pair)
            wc_pairs.append((g.home_team_id, g.away_team_id))

    if len(wc_pairs) != 2:
        return fallback_seeds

    # Identify the 2 bye clubs (Division Series G1 hosts) for this league.
    # NOTE: We only inspect the G1 home_team_id of each DS series (the bye club, fixed before
    # Oct 1) — never the DS opponent, so WC outcomes are never leaked during backfills!
    ordered_d = sorted(
        (
            g
            for g in all_postseason
            if g.game_type == "D"
            and g.home_team_id in teams_by_id
            and teams_by_id[g.home_team_id].league == league
        ),
        key=lambda g: (g.date, g.game_datetime, g.game_number, g.game_pk),
    )
    # Collect unique DS series G1 hosts (each bye team hosts its DS Game 1 first).
    ds_hosts: list[int] = []
    seen_d_series: set[frozenset[int]] = set()
    wc_team_set = {tid for pair in wc_pairs for tid in pair}
    for g in ordered_d:
        assert g.home_team_id is not None
        if g.home_team_id in wc_team_set:
            continue
        if g.away_team_id is not None:
            pair = frozenset({g.home_team_id, g.away_team_id})
            if pair in seen_d_series:
                continue
            seen_d_series.add(pair)
        if g.home_team_id not in ds_hosts:
            ds_hosts.append(g.home_team_id)

    if len(ds_hosts) != 2:
        # Infer bye teams from the 3 division winners minus whichever division winner is in WC.
        div_winner_set = set(fallback_seeds[:3])
        ds_hosts = [tid for tid in fallback_seeds[:3] if tid not in wc_team_set]
        if len(ds_hosts) != 2:
            return fallback_seeds
    else:
        div_winner_set = set(ds_hosts)
        # The 3rd division winner is the WC host from the remaining division.
        bye_divs = {teams_by_id[tid].division for tid in ds_hosts}
        for host_id, _ in wc_pairs:
            if teams_by_id[host_id].division not in bye_divs:
                div_winner_set.add(host_id)

    # Seed 1 & Seed 2 are the two bye clubs ordered by regular-season record + tiebreakers.
    ranked_byes = rank_by_record_with_tiebreakers(ds_hosts, stats, rng)
    s1, s2 = ranked_byes[0], ranked_byes[1]

    # Among the two WC series, the one hosted by a division winner is 3v6; the other is 4v5.
    wc_hosts = [pair[0] for pair in wc_pairs]
    bye_divs = {teams_by_id[s1].division, teams_by_id[s2].division}
    host0_is_div_winner = teams_by_id[wc_hosts[0]].division not in bye_divs
    host1_is_div_winner = teams_by_id[wc_hosts[1]].division not in bye_divs

    if host0_is_div_winner and not host1_is_div_winner:
        (s3, s6), (s4, s5) = wc_pairs[0], wc_pairs[1]
    elif host1_is_div_winner and not host0_is_div_winner:
        (s3, s6), (s4, s5) = wc_pairs[1], wc_pairs[0]
    else:
        # Fallback: whichever WC host is in fallback division winners is Seed 3.
        if wc_pairs[0][0] in fallback_seeds[:3]:
            (s3, s6), (s4, s5) = wc_pairs[0], wc_pairs[1]
        else:
            (s3, s6), (s4, s5) = wc_pairs[1], wc_pairs[0]

    return (s1, s2, s3, s4, s5, s6)


def _propagate_live_league(
    seeds: tuple[int, int, int, int, int, int],
    matrices: PlayoffMatrices,
    round_scores: dict[tuple[str, frozenset[int]], dict[int, int]],
) -> dict[int, float]:
    """Propagate exact league pennant odds using active (w_a, w_b) scores before as_of."""
    s1, s2, s3, s4, s5, s6 = seeds
    seed_num = {s1: 1, s2: 2, s3: 3, s4: 4, s5: 5, s6: 6}

    def get_score(game_type: str, team_a: int, team_b: int) -> tuple[int, int]:
        sc = round_scores.get((game_type, frozenset({team_a, team_b})))
        if sc is None:
            return (0, 0)
        return (sc.get(team_a, 0), sc.get(team_b, 0))

    # 1. Wild Card Series (Bo3, higher seed hosts all 3)
    w4, w5 = get_score("F", s4, s5)
    p_wc4 = matrices.series_prob(s4, s5, HOST_PATTERN_BO3, w_a=w4, w_b=w5)
    p_wc5 = 1.0 - p_wc4

    w3, w6 = get_score("F", s3, s6)
    p_wc3 = matrices.series_prob(s3, s6, HOST_PATTERN_BO3, w_a=w3, w_b=w6)
    p_wc6 = 1.0 - p_wc3

    # 2. Division Series (Bo5, 2-2-1, bye seed hosts)
    # Only read actual DS scores if the feeding WC series has ALREADY been decided before as_of!
    ds1_dist: dict[int, float] = {s1: 0.0, s4: 0.0, s5: 0.0}
    if w4 >= 2:
        ws1, ws4 = get_score("D", s1, s4)
        p = matrices.series_prob(s1, s4, HOST_PATTERN_BO5, w_a=ws1, w_b=ws4)
        ds1_dist[s1], ds1_dist[s4] = p, 1.0 - p
    elif w5 >= 2:
        ws1, ws5 = get_score("D", s1, s5)
        p = matrices.series_prob(s1, s5, HOST_PATTERN_BO5, w_a=ws1, w_b=ws5)
        ds1_dist[s1], ds1_dist[s5] = p, 1.0 - p
    else:
        p_1_4 = matrices.series_prob(s1, s4, HOST_PATTERN_BO5)
        p_1_5 = matrices.series_prob(s1, s5, HOST_PATTERN_BO5)
        ds1_dist[s1] = p_wc4 * p_1_4 + p_wc5 * p_1_5
        ds1_dist[s4] = p_wc4 * (1.0 - p_1_4)
        ds1_dist[s5] = p_wc5 * (1.0 - p_1_5)

    ds2_dist: dict[int, float] = {s2: 0.0, s3: 0.0, s6: 0.0}
    if w3 >= 2:
        ws2, ws3 = get_score("D", s2, s3)
        p = matrices.series_prob(s2, s3, HOST_PATTERN_BO5, w_a=ws2, w_b=ws3)
        ds2_dist[s2], ds2_dist[s3] = p, 1.0 - p
    elif w6 >= 2:
        ws2, ws6 = get_score("D", s2, s6)
        p = matrices.series_prob(s2, s6, HOST_PATTERN_BO5, w_a=ws2, w_b=ws6)
        ds2_dist[s2], ds2_dist[s6] = p, 1.0 - p
    else:
        p_2_3 = matrices.series_prob(s2, s3, HOST_PATTERN_BO5)
        p_2_6 = matrices.series_prob(s2, s6, HOST_PATTERN_BO5)
        ds2_dist[s2] = p_wc3 * p_2_3 + p_wc6 * p_2_6
        ds2_dist[s3] = p_wc3 * (1.0 - p_2_3)
        ds2_dist[s6] = p_wc6 * (1.0 - p_2_6)

    # 3. League Championship Series (Bo7, 2-3-2, smaller seed number hosts)
    ds1_decided = [tid for tid, p in ds1_dist.items() if p == 1.0]
    ds2_decided = [tid for tid, p in ds2_dist.items() if p == 1.0]

    pennant: dict[int, float] = {tid: 0.0 for tid in seeds}
    if len(ds1_decided) == 1 and len(ds2_decided) == 1:
        x, y = ds1_decided[0], ds2_decided[0]
        host, away = (x, y) if seed_num[x] < seed_num[y] else (y, x)
        w_h, w_a = get_score("L", host, away)
        p_host = matrices.series_prob(host, away, HOST_PATTERN_BO7, w_a=w_h, w_b=w_a)
        pennant[host] = p_host
        pennant[away] = 1.0 - p_host
    else:
        for x, px in ds1_dist.items():
            if px == 0.0:
                continue
            for y, py in ds2_dist.items():
                if py == 0.0:
                    continue
                joint = px * py
                if seed_num[x] < seed_num[y]:
                    p_x = matrices.series_prob(x, y, HOST_PATTERN_BO7)
                else:
                    p_x = 1.0 - matrices.series_prob(y, x, HOST_PATTERN_BO7)
                pennant[x] += joint * p_x
                pennant[y] += joint * (1.0 - p_x)

    return pennant


def simulate_live_postseason(
    standings: DerivedStandings,
    partition: GamePartition,
    predictor: Predictor,
    *,
    matrices: PlayoffMatrices | None = None,
    seed: int = 42,
) -> LivePostseasonResult:
    """Propagate exact World Series odds through the real MLB postseason bracket.

    Reads actual bracket matchups, seeds, and active `(w_a, w_b)` scores strictly
    from MLB's `F,D,L,W` schedule (`completed_postseason` for scores so backfills
    have zero lookahead leakage). Locks `div_prob` and `playoff_prob` to {0.0, 1.0}.
    """
    teams_by_id = {tid: rec.team for tid, rec in standings.records.items()}
    team_ids = sorted(teams_by_id.keys())
    active_matrices = (
        matrices if matrices is not None else precompute_playoff_matrices(team_ids, predictor)
    )

    stats = SeasonTiebreakStats.from_standings(standings)
    rng = np.random.default_rng(seed)

    all_postseason = partition.completed_postseason + partition.remaining_postseason
    al_seeds = _extract_league_seeds_from_schedule("AL", teams_by_id, all_postseason, stats, rng)
    nl_seeds = _extract_league_seeds_from_schedule("NL", teams_by_id, all_postseason, stats, rng)

    round_scores = _series_wins_by_round(partition.completed_postseason)
    round_hosts = _first_game_hosts_by_round(all_postseason)

    al_pennant = _propagate_live_league(al_seeds, active_matrices, round_scores)
    nl_pennant = _propagate_live_league(nl_seeds, active_matrices, round_scores)

    ws_probs: dict[int, float] = {tid: 0.0 for tid in team_ids}

    al_decided = [tid for tid, p in al_pennant.items() if p == 1.0]
    nl_decided = [tid for tid, p in nl_pennant.items() if p == 1.0]

    if len(al_decided) == 1 and len(nl_decided) == 1:
        al_champ, nl_champ = al_decided[0], nl_decided[0]
        pair = frozenset({al_champ, nl_champ})
        ws_host_pair = round_hosts.get(("W", pair))
        if ws_host_pair is not None:
            host, away = ws_host_pair
        elif ws_al_has_home_field(al_champ, nl_champ, stats, rng):
            host, away = al_champ, nl_champ
        else:
            host, away = nl_champ, al_champ

        sc = round_scores.get(("W", pair)) or {}
        w_h = sc.get(host, 0)
        w_a = sc.get(away, 0)
        p_host = active_matrices.series_prob(host, away, HOST_PATTERN_BO7, w_a=w_h, w_b=w_a)
        ws_probs[host] = p_host
        ws_probs[away] = 1.0 - p_host
    else:
        for al_tid, p_al in al_pennant.items():
            if p_al == 0.0:
                continue
            for nl_tid, p_nl in nl_pennant.items():
                if p_nl == 0.0:
                    continue
                joint = p_al * p_nl
                if ws_al_has_home_field(al_tid, nl_tid, stats, rng):
                    p_al_wins = active_matrices.series_prob(al_tid, nl_tid, HOST_PATTERN_BO7)
                else:
                    p_al_wins = 1.0 - active_matrices.series_prob(nl_tid, al_tid, HOST_PATTERN_BO7)
                ws_probs[al_tid] += joint * p_al_wins
                ws_probs[nl_tid] += joint * (1.0 - p_al_wins)

    div_winner_set = set(al_seeds[:3]) | set(nl_seeds[:3])
    playoff_set = set(al_seeds) | set(nl_seeds)

    div_probs = {tid: (1.0 if tid in div_winner_set else 0.0) for tid in team_ids}
    playoff_probs = {tid: (1.0 if tid in playoff_set else 0.0) for tid in team_ids}

    return LivePostseasonResult(
        al_seeds=al_seeds,
        nl_seeds=nl_seeds,
        div_probs=div_probs,
        playoff_probs=playoff_probs,
        ws_probs=ws_probs,
    )
