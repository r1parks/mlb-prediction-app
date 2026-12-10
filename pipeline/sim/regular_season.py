"""Vectorized regular-season Monte Carlo + exact playoff DP simulation engine.

Implements Section 5 of the Technical Design Document:
- Projected W-L record: exact expectation `W_curr + sum(p_i)` (zero MC jitter).
- Division & Playoff odds: vectorized NumPy Monte Carlo (`N >= 10,000` draws)
  invoking 3-stage MLB tiebreakers ONLY on draws with ties at qualification or
  seeding boundaries.
- World Series odds: Rao-Blackwellized exact Playoff Tree DP using precomputed
  30x30 Bo3/Bo5/Bo7 matrices during preseason/regular_season, and actual MLB
  bracket & active `(w_a, w_b)` scores during postseason/offseason.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from pipeline.model.base import Predictor
from pipeline.sim.playoffs import (
    PlayoffMatrices,
    accumulate_bracket_ws_probs_idx,
    precompute_playoff_matrices,
    simulate_live_postseason,
)
from pipeline.sim.tiebreakers import (
    _win_pct,
    resolve_league_bracket,
    ws_al_has_home_field,
)
from pipeline.state import DerivedStandings, GamePartition, SeasonPhase

DEFAULT_N_SIMS = 10_000
_CHUNK_SIZE = 2_000


@dataclass(frozen=True)
class TeamSimulationResult:
    """Unrounded floating-point simulation outputs for a single MLB club."""

    team_id: int
    proj_wins: float
    proj_losses: float
    div_prob: float
    playoff_prob: float
    ws_prob: float


@dataclass(frozen=True)
class SeasonSimulationResult:
    """Complete simulation output for all 30 clubs on `as_of_date`."""

    as_of_date: str
    season: int
    season_phase: SeasonPhase
    n_sims: int
    teams: dict[int, TeamSimulationResult]


class _LazyDrawTiebreakStats:
    """Zero-allocation view over a single MC draw satisfying the TiebreakStats protocol.

    Wins, intradivision wins, and intraleague wins are read in O(1) directly from
    pre-vectorized NumPy rows; H2H records are summed lazily ONLY for the few pairs
    of clubs actually involved in a tie on this draw.
    """

    __slots__ = (
        "_id_to_idx",
        "_total_wins",
        "_total_games",
        "_div_wins",
        "_div_games",
        "_lg_wins",
        "_lg_games",
        "_home_wins_row",
        "_base_h2h",
        "_rem_home_indices",
    )

    def __init__(
        self,
        id_to_idx: dict[int, int],
        total_wins: np.ndarray,
        total_games: np.ndarray,
        div_wins: np.ndarray,
        div_games: np.ndarray,
        lg_wins: np.ndarray,
        lg_games: np.ndarray,
        home_wins_row: np.ndarray,
        base_h2h: dict[tuple[int, int], int],
        rem_home_indices: dict[tuple[int, int], np.ndarray],
    ) -> None:
        self._id_to_idx = id_to_idx
        self._total_wins = total_wins
        self._total_games = total_games
        self._div_wins = div_wins
        self._div_games = div_games
        self._lg_wins = lg_wins
        self._lg_games = lg_games
        self._home_wins_row = home_wins_row
        self._base_h2h = base_h2h
        self._rem_home_indices = rem_home_indices

    def win_pct(self, team_id: int) -> float:
        i = self._id_to_idx[team_id]
        w = int(self._total_wins[i])
        return _win_pct(w, int(self._total_games[i]) - w)

    def div_pct(self, team_id: int) -> float:
        i = self._id_to_idx[team_id]
        w = int(self._div_wins[i])
        return _win_pct(w, int(self._div_games[i]) - w)

    def league_pct(self, team_id: int) -> float:
        i = self._id_to_idx[team_id]
        w = int(self._lg_wins[i])
        return _win_pct(w, int(self._lg_games[i]) - w)

    def head_to_head(self, team_a: int, team_b: int) -> tuple[int, int]:
        w_ab = self._base_h2h.get((team_a, team_b), 0)
        w_ba = self._base_h2h.get((team_b, team_a), 0)

        idx_a_home = self._rem_home_indices.get((team_a, team_b))
        if idx_a_home is not None:
            a_home_wins = int(self._home_wins_row[idx_a_home].sum())
            w_ab += a_home_wins
            w_ba += len(idx_a_home) - a_home_wins

        idx_b_home = self._rem_home_indices.get((team_b, team_a))
        if idx_b_home is not None:
            b_home_wins = int(self._home_wins_row[idx_b_home].sum())
            w_ba += b_home_wins
            w_ab += len(idx_b_home) - b_home_wins

        return (w_ab, w_ba)


def _compute_exact_projections(
    standings: DerivedStandings,
    partition: GamePartition,
    predictor: Predictor,
) -> tuple[dict[int, float], dict[int, float], list[float]]:
    """Compute exact expected W-L and per-game home win probs for remaining R games."""
    exp_add: dict[int, float] = {tid: 0.0 for tid in standings.records}
    game_probs: list[float] = []

    for game in partition.remaining_regular:
        assert game.home_team_id is not None and game.away_team_id is not None
        ctx = {
            "season": game.season,
            "date": game.date,
            "game_datetime": game.game_datetime,
            "venue_id": game.venue_id,
            "game_number": game.game_number,
            "home_starter_id": game.home_starter_id,
            "away_starter_id": game.away_starter_id,
        }
        p_home = predictor.predict_game(game.home_team_id, game.away_team_id, ctx=ctx)
        game_probs.append(p_home)
        exp_add[game.home_team_id] += p_home
        exp_add[game.away_team_id] += 1.0 - p_home

    proj_wins: dict[int, float] = {}
    proj_losses: dict[int, float] = {}
    for tid, rec in standings.records.items():
        total_games = rec.wins + rec.losses + rec.remaining_games
        pw = rec.wins + exp_add[tid]
        proj_wins[tid] = pw
        proj_losses[tid] = total_games - pw

    return proj_wins, proj_losses, game_probs


def _fast_league_seeds_no_ties(
    div_idx_groups: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    win_pcts: np.ndarray,
) -> tuple[int, int, int, int, int, int] | None:
    """Fast path returning Seeds 1-6 (as 0..29 indices) if ZERO ties exist at any boundary."""
    div_winners: list[int] = []
    wc_pool: list[int] = []

    for group in div_idx_groups:
        best_i = group[0]
        best_p = float(win_pcts[best_i])
        tied = False
        for i in group[1:]:
            p = float(win_pcts[i])
            if p > best_p:
                best_i = i
                best_p = p
                tied = False
            elif p == best_p:
                tied = True
        if tied:
            return None
        div_winners.append(best_i)
        for i in group:
            if i != best_i:
                wc_pool.append(i)

    p0 = float(win_pcts[div_winners[0]])
    p1 = float(win_pcts[div_winners[1]])
    p2 = float(win_pcts[div_winners[2]])
    if p0 == p1 or p0 == p2 or p1 == p2:
        return None
    div_winners.sort(key=lambda idx: float(win_pcts[idx]), reverse=True)

    wc_pool.sort(key=lambda idx: float(win_pcts[idx]), reverse=True)
    w0 = float(win_pcts[wc_pool[0]])
    w1 = float(win_pcts[wc_pool[1]])
    w2 = float(win_pcts[wc_pool[2]])
    w3 = float(win_pcts[wc_pool[3]])
    if w0 == w1 or w1 == w2 or w2 == w3:
        return None

    return (
        div_winners[0],
        div_winners[1],
        div_winners[2],
        wc_pool[0],
        wc_pool[1],
        wc_pool[2],
    )


def seed_draw(
    *,
    team_ids: tuple[int, ...],
    id_to_idx: dict[int, int],
    al_div_ids: dict[str, list[int]],
    nl_div_ids: dict[str, list[int]],
    al_div_idx: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    nl_div_idx: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    total_wins_row: np.ndarray,
    total_games: np.ndarray,
    win_pct_row: np.ndarray,
    div_wins_row: np.ndarray,
    div_total_games: np.ndarray,
    lg_wins_row: np.ndarray,
    lg_total_games: np.ndarray,
    home_wins_row: np.ndarray,
    base_h2h: dict[tuple[int, int], int],
    rem_home_indices: dict[tuple[int, int], np.ndarray],
    rng: np.random.Generator,
) -> tuple[
    tuple[int, int, int, int, int, int],
    tuple[int, int, int, int, int, int],
    Callable[[int, int], bool],
]:
    """Resolve AL/NL Seeds 1-6 (0..29 indices) and WS HFA comparator for one MC draw.

    Uses the zero-allocation fast path whenever no qualification/seeding boundary
    is tied, and lazily constructs `_LazyDrawTiebreakStats` only on draws with ties.
    """
    draw_stats: _LazyDrawTiebreakStats | None = None

    def _get_stats() -> _LazyDrawTiebreakStats:
        nonlocal draw_stats
        if draw_stats is None:
            draw_stats = _LazyDrawTiebreakStats(
                id_to_idx,
                total_wins_row,
                total_games,
                div_wins_row,
                div_total_games,
                lg_wins_row,
                lg_total_games,
                home_wins_row,
                base_h2h,
                rem_home_indices,
            )
        return draw_stats

    al_idx = _fast_league_seeds_no_ties(al_div_idx, win_pct_row)
    if al_idx is None:
        al_tids = resolve_league_bracket(al_div_ids, _get_stats(), rng)
        al_idx = (
            id_to_idx[al_tids[0]],
            id_to_idx[al_tids[1]],
            id_to_idx[al_tids[2]],
            id_to_idx[al_tids[3]],
            id_to_idx[al_tids[4]],
            id_to_idx[al_tids[5]],
        )

    nl_idx = _fast_league_seeds_no_ties(nl_div_idx, win_pct_row)
    if nl_idx is None:
        nl_tids = resolve_league_bracket(nl_div_ids, _get_stats(), rng)
        nl_idx = (
            id_to_idx[nl_tids[0]],
            id_to_idx[nl_tids[1]],
            id_to_idx[nl_tids[2]],
            id_to_idx[nl_tids[3]],
            id_to_idx[nl_tids[4]],
            id_to_idx[nl_tids[5]],
        )

    def _al_hosts_ws_idx(i_al: int, i_nl: int) -> bool:
        lhs = int(total_wins_row[i_al]) * int(total_games[i_nl])
        rhs = int(total_wins_row[i_nl]) * int(total_games[i_al])
        if lhs != rhs:
            return lhs > rhs
        return ws_al_has_home_field(team_ids[i_al], team_ids[i_nl], _get_stats(), rng)

    return al_idx, nl_idx, _al_hosts_ws_idx


def simulate_season(
    standings: DerivedStandings,
    partition: GamePartition,
    predictor: Predictor,
    season_phase: SeasonPhase,
    *,
    n_sims: int = DEFAULT_N_SIMS,
    seed: int | None = 42,
    matrices: PlayoffMatrices | None = None,
) -> SeasonSimulationResult:
    """Run hybrid exact + Monte Carlo season simulation for all 30 MLB clubs."""
    if n_sims < 1:
        raise ValueError("n_sims must be >= 1")

    team_ids = tuple(sorted(standings.records.keys()))
    n_teams = len(team_ids)
    if n_teams != 30:
        raise ValueError(f"Expected 30 MLB clubs, got {n_teams}")

    id_to_idx = {tid: idx for idx, tid in enumerate(team_ids)}
    proj_wins, proj_losses, game_probs = _compute_exact_projections(standings, partition, predictor)
    active_matrices = (
        matrices if matrices is not None else precompute_playoff_matrices(team_ids, predictor)
    )

    if season_phase == "offseason" and len(partition.completed_regular) == 0:
        raise ValueError(
            "Cannot simulate offseason standings for a season with 0 completed regular-season games "
            "(use select_active_season to display the prior completed season before preseason opens)."
        )

    if season_phase in ("postseason", "offseason") or len(partition.remaining_regular) == 0:
        live = simulate_live_postseason(
            standings,
            partition,
            predictor,
            matrices=active_matrices,
            seed=seed if seed is not None else 42,
        )
        teams_out = {
            tid: TeamSimulationResult(
                team_id=tid,
                proj_wins=proj_wins[tid],
                proj_losses=proj_losses[tid],
                div_prob=live.div_probs[tid],
                playoff_prob=live.playoff_probs[tid],
                ws_prob=live.ws_probs[tid],
            )
            for tid in team_ids
        }
        return SeasonSimulationResult(
            as_of_date=standings.as_of_date,
            season=standings.season,
            season_phase=season_phase,
            n_sims=0,
            teams=teams_out,
        )

    # Organize league -> division -> team indices & team IDs.
    al_div_ids: dict[str, list[int]] = defaultdict(list)
    nl_div_ids: dict[str, list[int]] = defaultdict(list)
    for tid in team_ids:
        team = standings.records[tid].team
        if team.league == "AL":
            al_div_ids[team.division].append(tid)
        else:
            nl_div_ids[team.division].append(tid)

    al_div_idx = tuple(
        tuple(id_to_idx[tid] for tid in al_div_ids[div]) for div in sorted(al_div_ids.keys())
    )
    nl_div_idx = tuple(
        tuple(id_to_idx[tid] for tid in nl_div_ids[div]) for div in sorted(nl_div_ids.keys())
    )
    assert len(al_div_idx) == 3 and len(nl_div_idx) == 3

    # Build vectorized incidence matrices for overall, intradivision, and intraleague wins,
    # plus per-pair remaining game indices for O(1) lazy H2H lookups.
    rem_games = partition.remaining_regular
    n_rem = len(rem_games)
    probs_arr = np.asarray(game_probs, dtype=np.float64)

    diff_all = np.zeros((n_rem, n_teams), dtype=np.float32)
    diff_div = np.zeros((n_rem, n_teams), dtype=np.float32)
    diff_lg = np.zeros((n_rem, n_teams), dtype=np.float32)

    rem_away_all = np.zeros(n_teams, dtype=np.int32)
    rem_away_div = np.zeros(n_teams, dtype=np.int32)
    rem_away_lg = np.zeros(n_teams, dtype=np.int32)
    rem_games_div = np.zeros(n_teams, dtype=np.int32)
    rem_games_lg = np.zeros(n_teams, dtype=np.int32)

    pair_lists: dict[tuple[int, int], list[int]] = defaultdict(list)

    for m, game in enumerate(rem_games):
        assert game.home_team_id is not None and game.away_team_id is not None
        h_tid, a_tid = game.home_team_id, game.away_team_id
        h_i, a_i = id_to_idx[h_tid], id_to_idx[a_tid]

        diff_all[m, h_i] = 1.0
        diff_all[m, a_i] = -1.0
        rem_away_all[a_i] += 1
        pair_lists[(h_tid, a_tid)].append(m)

        h_team = standings.records[h_tid].team
        a_team = standings.records[a_tid].team
        if h_team.division == a_team.division:
            diff_div[m, h_i] = 1.0
            diff_div[m, a_i] = -1.0
            rem_away_div[a_i] += 1
            rem_games_div[h_i] += 1
            rem_games_div[a_i] += 1
        if h_team.league == a_team.league:
            diff_lg[m, h_i] = 1.0
            diff_lg[m, a_i] = -1.0
            rem_away_lg[a_i] += 1
            rem_games_lg[h_i] += 1
            rem_games_lg[a_i] += 1

    rem_home_indices = {pair: np.asarray(idxs, dtype=np.int32) for pair, idxs in pair_lists.items()}
    base_h2h = standings.h2h_wins

    base_wins = np.array([standings.records[tid].wins for tid in team_ids], dtype=np.int32)
    total_games = np.array(
        [
            standings.records[tid].wins
            + standings.records[tid].losses
            + standings.records[tid].remaining_games
            for tid in team_ids
        ],
        dtype=np.int32,
    )
    div_base_wins = np.array([standings.records[tid].div_wins for tid in team_ids], dtype=np.int32)
    div_total_games = (
        np.array(
            [standings.records[tid].div_wins + standings.records[tid].div_losses for tid in team_ids],
            dtype=np.int32,
        )
        + rem_games_div
    )
    lg_base_wins = np.array([standings.records[tid].league_wins for tid in team_ids], dtype=np.int32)
    lg_total_games = (
        np.array(
            [standings.records[tid].league_wins + standings.records[tid].league_losses for tid in team_ids],
            dtype=np.int32,
        )
        + rem_games_lg
    )

    inv_total_games = 1.0 / total_games.astype(np.float64)
    base_plus_away_all = (base_wins + rem_away_all).astype(np.int32)
    base_plus_away_div = (div_base_wins + rem_away_div).astype(np.int32)
    base_plus_away_lg = (lg_base_wins + rem_away_lg).astype(np.int32)

    rng = np.random.default_rng(seed)

    div_counts = np.zeros(n_teams, dtype=np.int64)
    playoff_counts = np.zeros(n_teams, dtype=np.int64)
    ws_prob_sums = np.zeros(n_teams, dtype=np.float64)

    done = 0
    while done < n_sims:
        batch = min(_CHUNK_SIZE, n_sims - done)
        home_wins_mat = rng.random((batch, n_rem)) < probs_arr
        hw_f32 = home_wins_mat.astype(np.float32)

        total_wins_mat = base_plus_away_all[None, :] + np.rint(hw_f32 @ diff_all).astype(np.int32)
        div_wins_mat = base_plus_away_div[None, :] + np.rint(hw_f32 @ diff_div).astype(np.int32)
        lg_wins_mat = base_plus_away_lg[None, :] + np.rint(hw_f32 @ diff_lg).astype(np.int32)
        win_pct_mat = total_wins_mat.astype(np.float64) * inv_total_games[None, :]

        for b in range(batch):
            al_idx, nl_idx, al_hosts_ws_idx = seed_draw(
                team_ids=team_ids,
                id_to_idx=id_to_idx,
                al_div_ids=al_div_ids,
                nl_div_ids=nl_div_ids,
                al_div_idx=al_div_idx,
                nl_div_idx=nl_div_idx,
                total_wins_row=total_wins_mat[b],
                total_games=total_games,
                win_pct_row=win_pct_mat[b],
                div_wins_row=div_wins_mat[b],
                div_total_games=div_total_games,
                lg_wins_row=lg_wins_mat[b],
                lg_total_games=lg_total_games,
                home_wins_row=home_wins_mat[b],
                base_h2h=base_h2h,
                rem_home_indices=rem_home_indices,
                rng=rng,
            )

            div_counts[al_idx[0]] += 1
            div_counts[al_idx[1]] += 1
            div_counts[al_idx[2]] += 1
            div_counts[nl_idx[0]] += 1
            div_counts[nl_idx[1]] += 1
            div_counts[nl_idx[2]] += 1

            for idx in al_idx:
                playoff_counts[idx] += 1
            for idx in nl_idx:
                playoff_counts[idx] += 1

            accumulate_bracket_ws_probs_idx(
                al_idx, nl_idx, active_matrices, al_hosts_ws_idx, ws_prob_sums
            )

        done += batch

    inv_n = 1.0 / float(n_sims)
    teams_out = {
        tid: TeamSimulationResult(
            team_id=tid,
            proj_wins=proj_wins[tid],
            proj_losses=proj_losses[tid],
            div_prob=float(div_counts[i]) * inv_n,
            playoff_prob=float(playoff_counts[i]) * inv_n,
            ws_prob=float(ws_prob_sums[i]) * inv_n,
        )
        for i, tid in enumerate(team_ids)
    }

    return SeasonSimulationResult(
        as_of_date=standings.as_of_date,
        season=standings.season,
        season_phase=season_phase,
        n_sims=n_sims,
        teams=teams_out,
    )
