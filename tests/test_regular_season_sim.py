"""Integration and performance tests for pipeline.sim.regular_season (Step 5)."""

from __future__ import annotations

import gzip
import json
import time
from collections import defaultdict
from pathlib import Path

import pytest

from pipeline.ingest.normalize import Game, normalize_teams
from pipeline.model.elo import BasicEloPredictor
from pipeline.sim.regular_season import simulate_season
from pipeline.state import derive_standings, determine_season_phase, partition_games_as_of

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_2024_fixture() -> tuple[list[Game], list]:
    raw_bytes = gzip.decompress((FIXTURES_DIR / "games_2024.json.gz").read_bytes())
    games = [Game(**row) for row in json.loads(raw_bytes)]
    teams = normalize_teams(
        json.loads((FIXTURES_DIR / "mlb_teams_2024.json").read_text(encoding="utf-8")),
        season=2024,
    )
    return games, teams


def _assert_probability_invariants(res, standings) -> None:
    assert len(res.teams) == 30
    div_sums: dict[str, float] = defaultdict(float)
    league_po_sums: dict[str, float] = defaultdict(float)
    total_ws = 0.0

    for tid, sim in res.teams.items():
        rec = standings.records[tid]
        total_games = rec.wins + rec.losses + rec.remaining_games
        assert sim.proj_wins + sim.proj_losses == pytest.approx(total_games, abs=1e-9)
        assert 0.0 <= sim.div_prob <= 1.0
        assert 0.0 <= sim.playoff_prob <= 1.0
        assert 0.0 <= sim.ws_prob <= 1.0
        div_sums[rec.team.division] += sim.div_prob
        league_po_sums[rec.team.league] += sim.playoff_prob
        total_ws += sim.ws_prob

    assert len(div_sums) == 6
    for div_name, val in div_sums.items():
        assert val == pytest.approx(1.0, abs=1e-9), f"{div_name} div_prob sum={val}"
    assert league_po_sums["AL"] == pytest.approx(6.0, abs=1e-9)
    assert league_po_sums["NL"] == pytest.approx(6.0, abs=1e-9)
    assert total_ws == pytest.approx(1.0, abs=1e-9)


def test_exact_expected_wl_has_zero_mc_jitter_and_seed_determinism() -> None:
    games, teams = _load_2024_fixture()
    partition = partition_games_as_of(games, "2024-08-01")
    standings = derive_standings(teams, partition)
    phase = determine_season_phase(partition)

    elo = BasicEloPredictor()
    elo.fit(partition.completed_regular, prior={"as_of_date": "2024-08-01"})

    res_a = simulate_season(standings, partition, elo, phase, n_sims=500, seed=101)
    res_b = simulate_season(standings, partition, elo, phase, n_sims=500, seed=101)
    res_c = simulate_season(standings, partition, elo, phase, n_sims=500, seed=202)

    # Identical seed -> bit-for-bit identical simulation results.
    assert res_a == res_b

    # Different seed -> proj_wins and proj_losses MUST still be identical (exact expectation, 0 MC jitter).
    for tid in standings.records:
        assert res_a.teams[tid].proj_wins == pytest.approx(res_c.teams[tid].proj_wins, abs=1e-12)
        assert res_a.teams[tid].proj_losses == pytest.approx(res_c.teams[tid].proj_losses, abs=1e-12)

    _assert_probability_invariants(res_a, standings)


def test_simulate_season_all_four_phases_and_10k_runtime() -> None:
    games, teams = _load_2024_fixture()

    # 1. Preseason (0 completed games, full 2430 remaining games)
    p_pre = partition_games_as_of(games, "2024-03-20")
    st_pre = derive_standings(teams, p_pre)
    elo_pre = BasicEloPredictor()
    elo_pre.fit([], prior={"team_ids": [t.team_id for t in teams]})
    res_pre = simulate_season(st_pre, p_pre, elo_pre, "preseason", n_sims=1_000, seed=42)
    _assert_probability_invariants(res_pre, st_pre)

    # 2. Regular season (mid-season July 1) with full N = 10,000 draws -> verify invariants + speed.
    p_reg = partition_games_as_of(games, "2024-07-01")
    st_reg = derive_standings(teams, p_reg)
    elo_reg = BasicEloPredictor()
    elo_reg.fit(p_reg.completed_regular, prior={"as_of_date": "2024-07-01"})
    t0 = time.perf_counter()
    res_reg = simulate_season(st_reg, p_reg, elo_reg, "regular_season", n_sims=10_000, seed=42)
    elapsed = time.perf_counter() - t0
    _assert_probability_invariants(res_reg, st_reg)
    assert res_reg.n_sims == 10_000
    assert elapsed < 15.0, f"10,000-draw simulation took {elapsed:.2f}s (expected a few seconds)"

    # 3. Postseason (Oct 1): div_prob and playoff_prob lock to {0.0, 1.0}, exact bracket DP.
    p_post = partition_games_as_of(games, "2024-10-01")
    st_post = derive_standings(teams, p_post)
    elo_post = BasicEloPredictor()
    elo_post.fit(p_post.completed_regular, prior={"as_of_date": "2024-10-01"})
    res_post = simulate_season(st_post, p_post, elo_post, "postseason", n_sims=10_000, seed=42)
    _assert_probability_invariants(res_post, st_post)
    assert res_post.n_sims == 0
    assert all(r.div_prob in (0.0, 1.0) and r.playoff_prob in (0.0, 1.0) for r in res_post.teams.values())

    # 4. Offseason (Oct 31): Dodgers (119) locked at ws_prob == 1.0.
    p_off = partition_games_as_of(games, "2024-10-31")
    st_off = derive_standings(teams, p_off)
    res_off = simulate_season(st_off, p_off, elo_post, "offseason", n_sims=10_000, seed=42)
    _assert_probability_invariants(res_off, st_off)
    assert res_off.teams[119].ws_prob == 1.0
