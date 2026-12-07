"""Unit tests for post-2022 3-stage MLB tiebreakers and WS HFA tiebreak."""

from __future__ import annotations

import numpy as np

from pipeline.sim.tiebreakers import (
    SeasonTiebreakStats,
    rank_tied_teams,
    resolve_league_bracket,
    ws_al_has_home_field,
)


def _stats(
    wins: dict[int, int],
    *,
    losses: dict[int, int] | None = None,
    div_wins: dict[int, int] | None = None,
    div_losses: dict[int, int] | None = None,
    league_wins: dict[int, int] | None = None,
    league_losses: dict[int, int] | None = None,
    h2h: dict[tuple[int, int], int] | None = None,
) -> SeasonTiebreakStats:
    all_ids = set(wins.keys())
    return SeasonTiebreakStats(
        wins=wins,
        losses=losses if losses is not None else {t: 162 - w for t, w in wins.items()},
        div_wins=div_wins if div_wins is not None else {t: 26 for t in all_ids},
        div_losses=div_losses if div_losses is not None else {t: 26 for t in all_ids},
        league_wins=league_wins if league_wins is not None else {t: 58 for t in all_ids},
        league_losses=league_losses if league_losses is not None else {t: 58 for t in all_ids},
        h2h_wins=h2h if h2h is not None else {},
    )


def test_two_team_tiebreaker_steps_1_through_4() -> None:
    rng = np.random.default_rng(7)

    # Step 1: Head-to-Head decides
    s1 = _stats({1: 90, 2: 90}, h2h={(1, 2): 7, (2, 1): 6})
    assert rank_tied_teams([1, 2], s1, rng) == [1, 2]
    assert rank_tied_teams([2, 1], s1, rng) == [1, 2]

    # Step 2: Tied H2H -> Intradivision win % decides (applies even across divisions)
    s2 = _stats(
        {1: 90, 2: 90},
        h2h={(1, 2): 3, (2, 1): 3},
        div_wins={1: 28, 2: 31},
        div_losses={1: 24, 2: 21},
    )
    assert rank_tied_teams([1, 2], s2, rng) == [2, 1]

    # Step 3: Tied H2H & div -> Intraleague win % decides
    s3 = _stats(
        {1: 90, 2: 90},
        h2h={(1, 2): 3, (2, 1): 3},
        div_wins={1: 30, 2: 30},
        div_losses={1: 22, 2: 22},
        league_wins={1: 62, 2: 59},
        league_losses={1: 54, 2: 57},
    )
    assert rank_tied_teams([1, 2], s3, rng) == [1, 2]

    # Step 4+: Complete deadlock -> seeded coin-flip fallback (deterministic for same seed)
    s4 = _stats({1: 90, 2: 90}, h2h={(1, 2): 3, (2, 1): 3})
    r1 = rank_tied_teams([1, 2], s4, np.random.default_rng(123))
    r2 = rank_tied_teams([1, 2], s4, np.random.default_rng(123))
    assert r1 == r2
    assert set(r1) == {1, 2}


def test_three_team_tiebreaker_dominant_sweep_beats_combined_pct() -> None:
    """Team 1 beats both 2 (4-3) and 3 (4-3), while Team 2 crushed Team 3 (10-0).

    Even though Team 2 has higher combined H2H (13-4 vs 8-6), MLB Step 1a awards
    1st place to Team 1 because it won the season series against EVERY tied club;
    then {2, 3} restarts at 2-team Step 1 so Team 2 takes 2nd over Team 3.
    """
    stats = _stats(
        {1: 88, 2: 88, 3: 88},
        h2h={
            (1, 2): 4, (2, 1): 3,
            (1, 3): 4, (3, 1): 3,
            (2, 3): 10, (3, 2): 0,
        },
    )
    assert rank_tied_teams([1, 2, 3], stats, np.random.default_rng(0)) == [1, 2, 3]


def test_three_team_cycle_combined_h2h_and_recursive_two_team_reduction() -> None:
    """Cycle: 1 beat 2 (5-2), 2 beat 3 (4-3), 3 beat 1 (4-3).

    No club beat both others. Combined H2H:
      - Team 1: 8-6 (.571) -> 1st
      - Team 2: 6-8 (.429) vs Team 3: 7-7 (.500) -> 3 takes 2nd, 2 takes 3rd.
    """
    stats_cycle = _stats(
        {1: 88, 2: 88, 3: 88},
        h2h={
            (1, 2): 5, (2, 1): 2,
            (2, 3): 4, (3, 2): 3,
            (3, 1): 4, (1, 3): 3,
        },
    )
    assert rank_tied_teams([1, 2, 3], stats_cycle, np.random.default_rng(0)) == [1, 3, 2]

    # When Team 1 leads combined H2H while 2 and 3 tie in combined H2H, {2, 3}
    # must restart at 2-team H2H (where 2 beat 3, 5-2) rather than jumping to div %.
    stats_narrow = _stats(
        {1: 88, 2: 88, 3: 88},
        h2h={
            (1, 2): 5, (2, 1): 1,
            (2, 3): 5, (3, 2): 2,
            (3, 1): 4, (1, 3): 3,
        },
        # Give Team 3 better div_wins so test fails if it skipped 2-team H2H restart!
        div_wins={1: 20, 2: 20, 3: 40},
        div_losses={1: 32, 2: 32, 3: 12},
    )
    # Combined H2H: 1 is 8-5 (.615), 2 is 6-7 (.462), 3 is 6-8 (.429)... wait let's make 2 & 3 exact tie:
    stats_exact_narrow = _stats(
        {1: 88, 2: 88, 3: 88},
        h2h={
            (1, 2): 6, (2, 1): 1,
            (2, 3): 5, (3, 2): 2,
            (3, 1): 4, (1, 3): 3,
        },
        div_wins={1: 20, 2: 20, 3: 40},
        div_losses={1: 32, 2: 32, 3: 12},
    )
    # Combined H2H: 1=9-5 (.643), 2=6-8 (.429), 3=6-8 (.429) -> {2, 3} tied -> restart 2-team H2H -> 2 beat 3 (5-2)!
    assert rank_tied_teams([1, 2, 3], stats_exact_narrow, np.random.default_rng(0)) == [1, 2, 3]


def test_four_team_deadlock_splits_and_fallback() -> None:
    # 4-team tie splitting via Step 2 (div %) into two 2-team pairs {1, 2} and {3, 4},
    # each of which then resolves by 2-team H2H Step 1.
    stats = _stats(
        {1: 86, 2: 86, 3: 86, 4: 86},
        # Equal combined H2H (3-3 against everyone) except internal pair winners
        h2h={
            (1, 2): 2, (2, 1): 4,  # 2 beats 1
            (3, 4): 4, (4, 3): 2,  # 3 beats 4
            (1, 3): 4, (3, 1): 2,
            (2, 4): 2, (4, 2): 4,
            (1, 4): 3, (4, 1): 3,
            (2, 3): 3, (3, 2): 3,
        },
        # Combined H2H: 1=9-9, 2=9-9, 3=9-9, 4=9-9 (all exact .500 -> moves to Step 2!)
        div_wins={1: 30, 2: 30, 3: 25, 4: 25},
        div_losses={1: 22, 2: 22, 3: 27, 4: 27},
    )
    assert rank_tied_teams([1, 2, 3, 4], stats, np.random.default_rng(0)) == [2, 1, 3, 4]

    # 3-team tie deadlocked on H2H and intradivision % -> resolved by Step 3 (intraleague win %).
    lg_break = _stats(
        {1: 87, 2: 87, 3: 87},
        div_wins={1: 26, 2: 26, 3: 26},
        div_losses={1: 26, 2: 26, 3: 26},
        league_wins={1: 60, 2: 64, 3: 55},
        league_losses={1: 56, 2: 52, 3: 61},
    )
    assert rank_tied_teams([1, 2, 3], lg_break, np.random.default_rng(0)) == [2, 1, 3]

    # Complete 4-team deadlock through Steps 1-3 resolves cleanly via Step 4+ coin flip.
    deadlock = _stats({1: 85, 2: 85, 3: 85, 4: 85})
    ordered = rank_tied_teams([1, 2, 3, 4], deadlock, np.random.default_rng(42))
    assert set(ordered) == {1, 2, 3, 4}


def test_resolve_league_bracket_all_three_stages_and_161_game_win_pct() -> None:
    divisions = {
        "AL East": [1, 2, 3, 4, 5],
        "AL Central": [6, 7, 8, 9, 10],
        "AL West": [11, 12, 13, 14, 15],
    }
    # Stage 1: AL East 2-way tie at 95 wins (1 vs 2; 2 wins H2H -> 2 wins division, 1 enters WC pool & becomes WC #4!)
    # Stage 1: AL Central winner = 6 (95 wins -> ties with 2 for Seed 1/2 in Stage 3!)
    # Stage 1: AL West winner = 11 (91 wins in 161 games: 91-70 = .5652 > 91-71 = .5617!)
    # Stage 2: WC pool has 1 (95w -> WC1/Seed 4), plus 3-way tie at 88 wins among 3, 7, 12 for 2 remaining WC spots (Seeds 5 & 6)!
    wins = {
        1: 95, 2: 95, 3: 88, 4: 75, 5: 65,
        6: 95, 7: 88, 8: 76, 9: 70, 10: 60,
        11: 91, 12: 88, 13: 74, 14: 72, 15: 68,
    }
    losses = {t: 162 - w for t, w in wins.items()}
    losses[11] = 70  # 161-game season (91-70)

    stats = _stats(
        wins,
        losses=losses,
        h2h={
            # AL East division tie: 2 beats 1
            (2, 1): 8, (1, 2): 5,
            # Seed 1 vs 2 tie (div winners 2 vs 6): 6 beats 2
            (6, 2): 4, (2, 6): 2,
            # 3-way WC tie (3, 7, 12): 12 beats both 3 & 7 (dominant sweep -> Seed 5),
            # then 7 beats 3 (Seed 6, 3 eliminated!)
            (12, 3): 4, (3, 12): 2,
            (12, 7): 4, (7, 12): 3,
            (7, 3): 5, (3, 7): 1,
        },
    )

    seeds = resolve_league_bracket(divisions, stats, np.random.default_rng(0))
    # Seeds 1-3 (div winners): 6 (95w, beat 2), 2 (95w), 11 (91-70)
    # Seeds 4-6 (wild cards):  1 (95w), 12 (88w sweep), 7 (88w beat 3)
    assert seeds == (6, 2, 11, 1, 12, 7)


def test_ws_al_has_home_field_tiebreak_chain() -> None:
    rng = np.random.default_rng(9)

    # 1. Superior win % (including 161-game 92-69 > 162-game 92-70)
    s_pct = _stats({100: 92, 200: 92}, losses={100: 69, 200: 70})
    assert ws_al_has_home_field(100, 200, s_pct, rng) is True

    # 2. Equal win % -> Interleague H2H
    s_h2h = _stats({100: 95, 200: 95}, h2h={(100, 200): 1, (200, 100): 2})
    assert ws_al_has_home_field(100, 200, s_h2h, rng) is False

    # 3. Equal win % & H2H -> Intradivision win %
    s_div = _stats(
        {100: 95, 200: 95},
        h2h={(100, 200): 2, (200, 100): 2},
        div_wins={100: 34, 200: 30},
        div_losses={100: 18, 200: 22},
    )
    assert ws_al_has_home_field(100, 200, s_div, rng) is True

    # 4. Complete deadlock -> deterministic coin flip
    s_dead = _stats({100: 95, 200: 95})
    assert ws_al_has_home_field(100, 200, s_dead, np.random.default_rng(42)) == ws_al_has_home_field(
        100, 200, s_dead, np.random.default_rng(42)
    )
