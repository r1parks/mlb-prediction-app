"""Unit tests for exact playoff series DP, precomputed matrices, and live bracket DP."""

from __future__ import annotations

import gzip
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from pipeline.ingest.normalize import Game, normalize_teams
from pipeline.model.base import Predictor
from pipeline.model.elo import BasicEloPredictor
from pipeline.sim.playoffs import (
    HOST_PATTERN_BO3,
    HOST_PATTERN_BO5,
    HOST_PATTERN_BO7,
    evaluate_bracket_ws_probs,
    precompute_playoff_matrices,
    series_win_prob,
    simulate_live_postseason,
)
from pipeline.state import derive_standings, partition_games_as_of

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


class _FlatPredictor(Predictor):
    model_version = "flat-test"

    def __init__(self, p_home: float = 0.5) -> None:
        self._p_home = p_home

    def fit(self, games: Sequence[Game], prior: dict[str, Any] | None = None) -> None:
        pass

    def predict_game(self, home_id: int, away_id: int, ctx: dict[str, Any] | None = None) -> float:
        return self._p_home

    def get_team_metrics(self) -> dict[int, dict[str, float]]:
        return {}


def _load_2024_fixture_games() -> list[Game]:
    raw_bytes = gzip.decompress((FIXTURES_DIR / "games_2024.json.gz").read_bytes())
    return [Game(**row) for row in json.loads(raw_bytes)]


def test_series_win_prob_exact_analytical_values_and_in_progress_scores() -> None:
    # Equal teams with no HFA -> exact 0.5 for every series length from (0, 0).
    for pattern in (HOST_PATTERN_BO3, HOST_PATTERN_BO5, HOST_PATTERN_BO7):
        assert series_win_prob(0.5, 0.5, pattern) == pytest.approx(0.5, abs=1e-12)

    # Clinched / eliminated base cases.
    assert series_win_prob(0.54, 0.46, HOST_PATTERN_BO3, w_a=2, w_b=0) == 1.0
    assert series_win_prob(0.54, 0.46, HOST_PATTERN_BO3, w_a=1, w_b=2) == 0.0
    assert series_win_prob(0.54, 0.46, HOST_PATTERN_BO7, w_a=4, w_b=3) == 1.0
    assert series_win_prob(0.54, 0.46, HOST_PATTERN_BO7, w_a=2, w_b=4) == 0.0

    # Bo3 [0, 0, 0] with p_home = 0.54: P = p^2 * (3 - 2p).
    p = 0.54
    assert series_win_prob(p, 1 - p, HOST_PATTERN_BO3) == pytest.approx(p * p * (3 - 2 * p), abs=1e-12)

    # Bo5 [0, 0, 1, 1, 0] at (2, 2): only Game 5 remains at team_a's home -> exact p_a_home.
    assert series_win_prob(0.54, 0.46, HOST_PATTERN_BO5, w_a=2, w_b=2) == pytest.approx(0.54, abs=1e-12)

    # Bo5 [0, 0, 1, 1, 0] at (2, 0): team_b must win G3 (home), G4 (home), G5 (away).
    p_b_sweep_remaining = (1 - 0.46) * (1 - 0.46) * (1 - 0.54)
    assert series_win_prob(0.54, 0.46, HOST_PATTERN_BO5, w_a=2, w_b=0) == pytest.approx(
        1.0 - p_b_sweep_remaining, abs=1e-12
    )

    # Bo7 [0, 0, 1, 1, 1, 0, 0] at (3, 2): G6 & G7 both at team_a's home.
    assert series_win_prob(0.54, 0.46, HOST_PATTERN_BO7, w_a=3, w_b=2) == pytest.approx(
        1.0 - (1 - 0.54) ** 2, abs=1e-12
    )

    # Invalid inputs raise ValueError.
    with pytest.raises(ValueError, match="odd positive length"):
        series_win_prob(0.5, 0.5, (0, 1))
    with pytest.raises(ValueError, match="Invalid series score"):
        series_win_prob(0.5, 0.5, HOST_PATTERN_BO3, w_a=3, w_b=0)
    with pytest.raises(ValueError, match="Both teams cannot have clinched"):
        series_win_prob(0.5, 0.5, HOST_PATTERN_BO3, w_a=2, w_b=2)


def test_equal_rating_symmetry_and_ws_probability_conservation() -> None:
    al_seeds = (1, 2, 3, 4, 5, 6)
    nl_seeds = (7, 8, 9, 10, 11, 12)
    all_ids = list(al_seeds + nl_seeds)

    # 1. Exact symmetry when p_home = p_away = 0.5 (no HFA):
    #    Bye seeds (1,2 in each league) win WS with probability (1/2)^3 = 1/8 = 0.125;
    #    Wild Card seeds (3..6 in each league) win WS with probability (1/2)^4 = 1/16 = 0.0625.
    mat_even = precompute_playoff_matrices(all_ids, _FlatPredictor(0.5))
    ws_even = evaluate_bracket_ws_probs(al_seeds, nl_seeds, mat_even, lambda a, n: True)
    assert sum(ws_even.values()) == pytest.approx(1.0, abs=1e-12)
    for bye_tid in (1, 2, 7, 8):
        assert ws_even[bye_tid] == pytest.approx(0.125, abs=1e-12)
    for wc_tid in (3, 4, 5, 6, 9, 10, 11, 12):
        assert ws_even[wc_tid] == pytest.approx(0.0625, abs=1e-12)

    # 2. Non-zero HFA (0.54): higher seeds get strictly better odds, sum still exact 1.0.
    mat_hfa = precompute_playoff_matrices(all_ids, _FlatPredictor(0.54))
    ws_hfa = evaluate_bracket_ws_probs(al_seeds, nl_seeds, mat_hfa, lambda a, n: a < n)
    assert sum(ws_hfa.values()) == pytest.approx(1.0, abs=1e-12)
    assert ws_hfa[1] > ws_hfa[3] > ws_hfa[6]
    assert ws_hfa[4] > ws_hfa[5]
    assert ws_hfa[7] > ws_hfa[9] > ws_hfa[12]


def test_live_postseason_actual_2024_bracket_progression_and_zero_lookahead() -> None:
    games_2024 = _load_2024_fixture_games()
    teams_2024 = normalize_teams(
        json.loads((FIXTURES_DIR / "mlb_teams_2024.json").read_text(encoding="utf-8")),
        season=2024,
    )
    abbr = {t.team_id: t.abbr for t in teams_2024}

    elo = BasicEloPredictor()
    elo.fit(games_2024)  # Elo trains strictly on regular-season games (ignores postseason).

    # Oct 1 (pre-WC Game 1): exact 2024 seeds, all 12 teams have ws_prob > 0, sum == 1.0.
    p_oct1 = partition_games_as_of(games_2024, "2024-10-01")
    st_oct1 = derive_standings(teams_2024, p_oct1)
    live_oct1 = simulate_live_postseason(st_oct1, p_oct1, elo)

    assert [abbr[t] for t in live_oct1.al_seeds] == ["NYY", "CLE", "HOU", "BAL", "KC", "DET"]
    assert [abbr[t] for t in live_oct1.nl_seeds] == ["LAD", "PHI", "MIL", "SD", "ATL", "NYM"]
    assert sum(live_oct1.div_probs.values()) == 6.0
    assert sum(live_oct1.playoff_probs.values()) == 12.0
    assert set(live_oct1.div_probs.values()) == {0.0, 1.0}
    assert set(live_oct1.playoff_probs.values()) == {0.0, 1.0}
    assert sum(live_oct1.ws_probs.values()) == pytest.approx(1.0, abs=1e-12)
    for tid in live_oct1.al_seeds + live_oct1.nl_seeds:
        assert live_oct1.ws_probs[tid] > 0.0

    # Oct 2 (after WC Game 1, BEFORE WC Game 2):
    # Teams down 0-1 (HOU=117, BAL=110, MIL=158, ATL=144) must still have ws_prob > 0 (zero lookahead!)
    # and strictly lower ws_prob than on Oct 1.
    p_oct2 = partition_games_as_of(games_2024, "2024-10-02")
    live_oct2 = simulate_live_postseason(derive_standings(teams_2024, p_oct2), p_oct2, elo)
    assert sum(live_oct2.ws_probs.values()) == pytest.approx(1.0, abs=1e-12)
    for trailing_tid in (117, 110, 158, 144):
        assert 0.0 < live_oct2.ws_probs[trailing_tid] < live_oct1.ws_probs[trailing_tid]

    # Oct 30 (morning of WS Game 5: LAD leads NYY 3-1):
    # Only LAD (119) and NYY (147) have positive ws_prob; LAD heavily favored (> 85%).
    p_oct30 = partition_games_as_of(games_2024, "2024-10-30")
    live_oct30 = simulate_live_postseason(derive_standings(teams_2024, p_oct30), p_oct30, elo)
    nonzero_oct30 = {tid: p for tid, p in live_oct30.ws_probs.items() if p > 0.0}
    assert set(nonzero_oct30.keys()) == {119, 147}
    assert live_oct30.ws_probs[119] + live_oct30.ws_probs[147] == pytest.approx(1.0, abs=1e-12)
    assert live_oct30.ws_probs[119] > 0.85

    # Oct 31 (morning after LAD clinches WS 4-1): LAD = 1.0, all others = 0.0.
    p_oct31 = partition_games_as_of(games_2024, "2024-10-31")
    live_oct31 = simulate_live_postseason(derive_standings(teams_2024, p_oct31), p_oct31, elo)
    assert live_oct31.ws_probs[119] == 1.0
    assert sum(live_oct31.ws_probs.values()) == pytest.approx(1.0, abs=1e-12)


def test_live_postseason_ds_hosts_fallback_seed6_advancement_and_ws_hfa_fallback() -> None:
    """Cover live postseason branches: DS hosts inferred without D games, Seed 6 advancing, WS before W scheduled."""
    games_2024 = _load_2024_fixture_games()
    teams_2024 = normalize_teams(
        json.loads((FIXTURES_DIR / "mlb_teams_2024.json").read_text(encoding="utf-8")),
        season=2024,
    )
    elo = BasicEloPredictor()
    elo.fit(games_2024)

    # 1. Strip D/L/W games (simulating live Oct 1 morning when only F games exist) -> ds_hosts inferred cleanly!
    r_and_f_only = [g for g in games_2024 if g.game_type in ("R", "F")]
    p_rf = partition_games_as_of(r_and_f_only, "2024-10-01")
    live_rf = simulate_live_postseason(derive_standings(teams_2024, p_rf), p_rf, elo)
    assert len(live_rf.al_seeds) == 6 and len(live_rf.nl_seeds) == 6
    assert sum(live_rf.ws_probs.values()) == pytest.approx(1.0, abs=1e-12)

    # 2. Oct 6 (after Seed 6 DET beat Seed 3 HOU 2-0 and Seed 6 NYM beat Seed 3 MIL 2-1 -> DS2 with seed 6 active!)
    p_oct6 = partition_games_as_of(games_2024, "2024-10-06")
    live_oct6 = simulate_live_postseason(derive_standings(teams_2024, p_oct6), p_oct6, elo)
    assert live_oct6.ws_probs[116] > 0.0  # DET (AL Seed 6) alive in ALDS
    assert live_oct6.ws_probs[121] > 0.0  # NYM (NL Seed 6) alive in NLDS
    assert sum(live_oct6.ws_probs.values()) == pytest.approx(1.0, abs=1e-12)

    # 3. Both LCS clinched, but W games not yet scheduled -> WS host determined via ws_al_has_home_field fallback!
    no_ws_sched = [g for g in games_2024 if g.game_type != "W"]
    p_pre_ws = partition_games_as_of(no_ws_sched, "2024-10-25")
    live_pre_ws = simulate_live_postseason(derive_standings(teams_2024, p_pre_ws), p_pre_ws, elo)
    nonzero = {tid for tid, p in live_pre_ws.ws_probs.items() if p > 0.0}
    assert nonzero == {119, 147}
    assert sum(live_pre_ws.ws_probs.values()) == pytest.approx(1.0, abs=1e-12)
