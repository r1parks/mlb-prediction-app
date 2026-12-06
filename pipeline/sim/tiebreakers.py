"""Post-2022 MLB 3-stage tiebreaker resolution (qualification, seeding, and WS HFA).

Implements Section 5 of the Technical Design Document:
- Stage 1: Division winners (break 1st-place ties in each division; non-winners
  enter the 12-team Wild Card pool).
- Stage 2: Wild Card qualifiers (select 3 clubs from the 12 non-division winners).
- Stage 3: Bracket seeding (Seeds 1-3 among division winners; Seeds 4-6 among
  Wild Card qualifiers).

Tiebreaker order for a tied group:
  1. Head-to-Head (2-team H2H win %; for 3+ teams, check if one club beat every
     other tied club, else rank by combined H2H win % among tied clubs; restart
     at Step 1 whenever a multi-team tie narrows).
  2. Intradivision win % (applies even to cross-division Wild Card ties).
  3. Intraleague win %.
  4+ Pragmatic v1 fallback via seeded RNG coin flip.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from pipeline.state import DerivedStandings


def _win_pct(wins: int, losses: int) -> float:
    total = wins + losses
    if total <= 0:
        return 0.5
    # Distinct MLB win percentages (total <= 162) differ by >= 1/(162*161) ~= 3.83e-5,
    # so rounding to 12 decimals is mathematically exact while avoiding Fraction overhead.
    return round(wins / total, 12)


class TiebreakStats(Protocol):
    """Protocol satisfied by both SeasonTiebreakStats and fast lazy MC draw views."""

    def win_pct(self, team_id: int) -> float: ...
    def div_pct(self, team_id: int) -> float: ...
    def league_pct(self, team_id: int) -> float: ...
    def head_to_head(self, team_a: int, team_b: int) -> tuple[int, int]: ...


@dataclass(frozen=True)
class SeasonTiebreakStats:
    """Regular-season W-L and tiebreaker records for a completed (real or simulated) season."""

    wins: Mapping[int, int]
    losses: Mapping[int, int]
    div_wins: Mapping[int, int]
    div_losses: Mapping[int, int]
    league_wins: Mapping[int, int]
    league_losses: Mapping[int, int]
    h2h_wins: Mapping[tuple[int, int], int]

    def win_pct(self, team_id: int) -> float:
        return _win_pct(self.wins[team_id], self.losses[team_id])

    def div_pct(self, team_id: int) -> float:
        return _win_pct(self.div_wins[team_id], self.div_losses[team_id])

    def league_pct(self, team_id: int) -> float:
        return _win_pct(self.league_wins[team_id], self.league_losses[team_id])

    def head_to_head(self, team_a: int, team_b: int) -> tuple[int, int]:
        return (self.h2h_wins.get((team_a, team_b), 0), self.h2h_wins.get((team_b, team_a), 0))

    @classmethod
    def from_standings(cls, standings: DerivedStandings) -> SeasonTiebreakStats:
        return cls(
            wins={tid: r.wins for tid, r in standings.records.items()},
            losses={tid: r.losses for tid, r in standings.records.items()},
            div_wins={tid: r.div_wins for tid, r in standings.records.items()},
            div_losses={tid: r.div_losses for tid, r in standings.records.items()},
            league_wins={tid: r.league_wins for tid, r in standings.records.items()},
            league_losses={tid: r.league_losses for tid, r in standings.records.items()},
            h2h_wins=standings.h2h_wins,
        )


def _group_by_key_desc(
    team_ids: Sequence[int],
    key_fn,
) -> list[list[int]]:
    buckets: dict[float, list[int]] = defaultdict(list)
    for tid in team_ids:
        buckets[key_fn(tid)].append(tid)
    return [buckets[k] for k in sorted(buckets.keys(), reverse=True)]


def _coin_flip_order(team_ids: Sequence[int], rng: np.random.Generator) -> list[int]:
    items = sorted(team_ids)
    perm = rng.permutation(len(items))
    return [items[int(i)] for i in perm]


def _resolve_two_team_tie(
    team_a: int,
    team_b: int,
    stats: TiebreakStats,
    rng: np.random.Generator,
) -> list[int]:
    # Step 1: Head-to-Head win %
    w_ab, w_ba = stats.head_to_head(team_a, team_b)
    if w_ab != w_ba:
        return [team_a, team_b] if w_ab > w_ba else [team_b, team_a]

    # Step 2: Intradivision win %
    div_a, div_b = stats.div_pct(team_a), stats.div_pct(team_b)
    if div_a != div_b:
        return [team_a, team_b] if div_a > div_b else [team_b, team_a]

    # Step 3: Intraleague win %
    lg_a, lg_b = stats.league_pct(team_a), stats.league_pct(team_b)
    if lg_a != lg_b:
        return [team_a, team_b] if lg_a > lg_b else [team_b, team_a]

    # Step 4+: Pragmatic v1 coin-flip fallback
    return _coin_flip_order([team_a, team_b], rng)


def _find_dominant_h2h_club(group: Sequence[int], stats: TiebreakStats) -> int | None:
    """Return the unique club in `group` with a winning H2H record against every other club."""
    for candidate in group:
        beats_all = True
        for opp in group:
            if opp == candidate:
                continue
            w_cand, w_opp = stats.head_to_head(candidate, opp)
            if w_cand <= w_opp:
                beats_all = False
                break
        if beats_all:
            return candidate
    return None


def _combined_h2h_pct(team_id: int, group: Sequence[int], stats: TiebreakStats) -> float:
    wins = 0
    losses = 0
    for opp in group:
        if opp == team_id:
            continue
        w_t, w_o = stats.head_to_head(team_id, opp)
        wins += w_t
        losses += w_o
    return _win_pct(wins, losses)


def rank_tied_teams(
    tied_ids: Sequence[int],
    stats: TiebreakStats,
    rng: np.random.Generator,
) -> list[int]:
    """Return `tied_ids` ordered from best to worst under post-2022 MLB tiebreaker rules."""
    n = len(tied_ids)
    if n <= 1:
        return list(tied_ids)
    if n == 2:
        return _resolve_two_team_tie(tied_ids[0], tied_ids[1], stats, rng)

    # Step 1a (3+ teams): Check if one club beat every other tied club head-to-head.
    dominant = _find_dominant_h2h_club(tied_ids, stats)
    if dominant is not None:
        remaining = [tid for tid in tied_ids if tid != dominant]
        return [dominant] + rank_tied_teams(remaining, stats, rng)

    # Step 1b (3+ teams): Combined H2H win % among all tied clubs.
    h2h_groups = _group_by_key_desc(
        tied_ids,
        lambda tid: _combined_h2h_pct(tid, tied_ids, stats),
    )
    if len(h2h_groups) > 1:
        ordered: list[int] = []
        for sub in h2h_groups:
            ordered.extend(rank_tied_teams(sub, stats, rng))
        return ordered

    # Step 2: Intradivision win % (applies even across divisions in Wild Card ties).
    div_groups = _group_by_key_desc(tied_ids, stats.div_pct)
    if len(div_groups) > 1:
        ordered = []
        for sub in div_groups:
            ordered.extend(rank_tied_teams(sub, stats, rng))
        return ordered

    # Step 3: Intraleague win %.
    lg_groups = _group_by_key_desc(tied_ids, stats.league_pct)
    if len(lg_groups) > 1:
        ordered = []
        for sub in lg_groups:
            ordered.extend(rank_tied_teams(sub, stats, rng))
        return ordered

    # Step 4+: Pragmatic v1 coin-flip fallback.
    return _coin_flip_order(tied_ids, rng)


def rank_by_record_with_tiebreakers(
    team_ids: Sequence[int],
    stats: TiebreakStats,
    rng: np.random.Generator,
) -> list[int]:
    """Rank `team_ids` by descending win %, invoking MLB tiebreakers only on tied groups."""
    groups = _group_by_key_desc(team_ids, stats.win_pct)
    ordered: list[int] = []
    for group in groups:
        if len(group) == 1:
            ordered.append(group[0])
        else:
            ordered.extend(rank_tied_teams(group, stats, rng))
    return ordered


def resolve_league_bracket(
    league_divisions: Mapping[str, Sequence[int]],
    stats: TiebreakStats,
    rng: np.random.Generator,
) -> tuple[int, int, int, int, int, int]:
    """Resolve Seeds 1-6 for one MLB league strictly in 3 stages.

    Args:
        league_divisions: Mapping of the 3 division names in the league -> 5 team IDs each.
        stats: Completed regular-season records & tiebreaker matrices.
        rng: NumPy Generator for Step 4+ coin-flip fallbacks.

    Returns:
        6-tuple `(seed1, seed2, seed3, seed4, seed5, seed6)` where seeds 1-3 are
        division winners and seeds 4-6 are Wild Card qualifiers.
    """
    if len(league_divisions) != 3:
        raise ValueError(f"Expected 3 divisions in league, got {len(league_divisions)}")

    # Stage 1: Division winners (1st place in each division; non-winners enter WC pool).
    div_winners: list[int] = []
    wc_pool: list[int] = []
    for div_name in sorted(league_divisions.keys()):
        div_teams = list(league_divisions[div_name])
        groups = _group_by_key_desc(div_teams, stats.win_pct)
        top_group = groups[0]
        if len(top_group) == 1:
            winner = top_group[0]
        else:
            winner = rank_tied_teams(top_group, stats, rng)[0]
        div_winners.append(winner)
        for tid in div_teams:
            if tid != winner:
                wc_pool.append(tid)

    # Stage 2: Wild Card qualifiers (top 3 among the 12 non-division winners).
    wc_groups = _group_by_key_desc(wc_pool, stats.win_pct)
    wild_cards: list[int] = []
    for group in wc_groups:
        needed = 3 - len(wild_cards)
        if needed <= 0:
            break
        if len(group) <= needed:
            wild_cards.extend(group)
        else:
            ranked_cutline = rank_tied_teams(group, stats, rng)
            wild_cards.extend(ranked_cutline[:needed])
            break

    # Stage 3: Bracket seeding within division winners (1-3) and Wild Cards (4-6).
    seeded_divs = rank_by_record_with_tiebreakers(div_winners, stats, rng)
    seeded_wcs = rank_by_record_with_tiebreakers(wild_cards, stats, rng)

    return (
        seeded_divs[0],
        seeded_divs[1],
        seeded_divs[2],
        seeded_wcs[0],
        seeded_wcs[1],
        seeded_wcs[2],
    )


def ws_al_has_home_field(
    al_team: int,
    nl_team: int,
    stats: TiebreakStats,
    rng: np.random.Generator,
) -> bool:
    """Return True if the AL champion hosts Games 1, 2, 6, 7 of the World Series.

    Post-2022 MLB rule:
      1. Superior regular-season win %
      2. Interleague head-to-head record between the two clubs
      3. Intradivision win %
      4. Seeded coin flip fallback
    """
    pct_al, pct_nl = stats.win_pct(al_team), stats.win_pct(nl_team)
    if pct_al != pct_nl:
        return pct_al > pct_nl

    w_al, w_nl = stats.head_to_head(al_team, nl_team)
    if w_al != w_nl:
        return w_al > w_nl

    div_al, div_nl = stats.div_pct(al_team), stats.div_pct(nl_team)
    if div_al != div_nl:
        return div_al > div_nl

    return bool(rng.random() < 0.5)
