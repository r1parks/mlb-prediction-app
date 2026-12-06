"""Regular-season Monte Carlo simulation, MLB tiebreakers, and exact playoff DP."""

from pipeline.sim.playoffs import (
    HOST_PATTERN_BO3,
    HOST_PATTERN_BO5,
    HOST_PATTERN_BO7,
    LivePostseasonResult,
    PlayoffMatrices,
    evaluate_bracket_ws_probs,
    precompute_playoff_matrices,
    series_win_prob,
    series_win_prob_from_predictor,
    simulate_live_postseason,
)
from pipeline.sim.regular_season import (
    DEFAULT_N_SIMS,
    SeasonSimulationResult,
    TeamSimulationResult,
    simulate_season,
)
from pipeline.sim.tiebreakers import (
    SeasonTiebreakStats,
    rank_by_record_with_tiebreakers,
    rank_tied_teams,
    resolve_league_bracket,
    ws_al_has_home_field,
)

__all__ = [
    "DEFAULT_N_SIMS",
    "HOST_PATTERN_BO3",
    "HOST_PATTERN_BO5",
    "HOST_PATTERN_BO7",
    "LivePostseasonResult",
    "PlayoffMatrices",
    "SeasonSimulationResult",
    "SeasonTiebreakStats",
    "TeamSimulationResult",
    "evaluate_bracket_ws_probs",
    "precompute_playoff_matrices",
    "rank_by_record_with_tiebreakers",
    "rank_tied_teams",
    "resolve_league_bracket",
    "series_win_prob",
    "series_win_prob_from_predictor",
    "simulate_live_postseason",
    "simulate_season",
    "ws_al_has_home_field",
]
