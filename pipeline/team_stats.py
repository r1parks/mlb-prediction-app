"""Season-to-date aggregate team stats derived strictly before `as_of_date`.

Computes per-club batting, pitching, and defense stats over
`partition.completed_regular` with zero lookahead leakage:
  - Schedule-derived: `games_played`, `win_pct`, `runs_per_game`,
    `runs_allowed_per_game`, `run_diff_per_game` (and linescore fallback for
    `hits_per_game`, `errors_per_game` when boxscores are unavailable).
  - Boxscore-derived: `woba`, `pitch_fip`, `pitch_k_bb_pct` (combining starting
    pitchers and bullpen), plus boxscore `hits_per_game` and `errors_per_game`.

Coverage protection: if boxscores are only partially available for a club
(`0 < box_games / games_played < min_box_coverage`), logs a warning and returns
`None` for boxscore-only rates rather than publishing skewed partial-season
numbers alongside full-season run averages.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pipeline.games import game_winner_loser
from pipeline.ingest.boxscores import GameBoxscore
from pipeline.ingest.normalize import Team
from pipeline.state import GamePartition

logger = logging.getLogger(__name__)

FIP_CONSTANT = 3.10
DEFAULT_MIN_BOX_COVERAGE = 0.95


@dataclass(frozen=True)
class TeamAggregateStats:
    """Season-to-date aggregate team stats derived strictly from completed regular-season games."""

    games_played: int
    box_games: int = 0
    win_pct: float | None = None
    runs_per_game: float | None = None
    runs_allowed_per_game: float | None = None
    run_diff_per_game: float | None = None
    hits_per_game: float | None = None
    errors_per_game: float | None = None
    woba: float | None = None
    pitch_fip: float | None = None
    pitch_k_bb_pct: float | None = None


class _TeamStatAccumulator:
    """Mutable per-club accumulator cleanly separating batting, pitching, and fallback paths."""

    __slots__ = (
        "team_id",
        "games_played",
        "wins",
        "runs_scored",
        "runs_allowed",
        "hits",
        "hits_games",
        "errors",
        "errors_games",
        "box_games",
        "woba_num",
        "woba_den",
        "p_bf",
        "p_so",
        "p_bb",
        "p_hbp",
        "p_hr",
        "p_outs",
    )

    def __init__(self, team_id: int) -> None:
        self.team_id = team_id
        self.games_played = 0
        self.wins = 0
        self.runs_scored = 0
        self.runs_allowed = 0
        self.hits = 0
        self.hits_games = 0
        self.errors = 0
        self.errors_games = 0
        self.box_games = 0
        self.woba_num = 0.0
        self.woba_den = 0
        self.p_bf = 0
        self.p_so = 0
        self.p_bb = 0
        self.p_hbp = 0
        self.p_hr = 0
        self.p_outs = 0

    def add_game_result(self, *, runs_scored: int, runs_allowed: int, won: bool) -> None:
        self.games_played += 1
        if won:
            self.wins += 1
        self.runs_scored += runs_scored
        self.runs_allowed += runs_allowed

    def add_linescore_fallback(self, *, hits: int | None, errors: int | None) -> None:
        if hits is not None:
            self.hits += hits
            self.hits_games += 1
        if errors is not None:
            self.errors += errors
            self.errors_games += 1

    def add_boxscore(self, box: GameBoxscore, *, side: Literal["home", "away"]) -> None:
        self.box_games += 1

        if side == "home":
            ab = box.home_bat_ab
            h = box.home_bat_h
            b2 = box.home_bat_2b
            b3 = box.home_bat_3b
            hr = box.home_bat_hr
            bb = box.home_bat_bb
            ibb = box.home_bat_ibb
            hbp = box.home_bat_hbp
            sf = box.home_bat_sf
            fld_errors = box.home_fld_errors
            sp_bf, bp_bf = box.home_sp_bf, box.home_bp_bf
            sp_so, bp_so = box.home_sp_so, box.home_bp_so
            sp_bb, bp_bb = box.home_sp_bb, box.home_bp_bb
            sp_hbp, bp_hbp = box.home_sp_hbp, box.home_bp_hbp
            sp_hr, bp_hr = box.home_sp_hr, box.home_bp_hr
            sp_outs, bp_outs = box.home_sp_outs, box.home_bp_outs
        else:
            ab = box.away_bat_ab
            h = box.away_bat_h
            b2 = box.away_bat_2b
            b3 = box.away_bat_3b
            hr = box.away_bat_hr
            bb = box.away_bat_bb
            ibb = box.away_bat_ibb
            hbp = box.away_bat_hbp
            sf = box.away_bat_sf
            fld_errors = box.away_fld_errors
            sp_bf, bp_bf = box.away_sp_bf, box.away_bp_bf
            sp_so, bp_so = box.away_sp_so, box.away_bp_so
            sp_bb, bp_bb = box.away_sp_bb, box.away_bp_bb
            sp_hbp, bp_hbp = box.away_sp_hbp, box.away_bp_hbp
            sp_hr, bp_hr = box.away_sp_hr, box.away_bp_hr
            sp_outs, bp_outs = box.away_sp_outs, box.away_bp_outs

        self.hits += h
        self.hits_games += 1
        self.errors += fld_errors
        self.errors_games += 1

        ubb = max(0, bb - ibb)
        singles = max(0, h - b2 - b3 - hr)
        self.woba_num += (
            0.69 * ubb
            + 0.72 * hbp
            + 0.89 * singles
            + 1.27 * b2
            + 1.62 * b3
            + 2.10 * hr
        )
        self.woba_den += ab + ubb + sf + hbp

        self.p_bf += sp_bf + bp_bf
        self.p_so += sp_so + bp_so
        self.p_bb += sp_bb + bp_bb
        self.p_hbp += sp_hbp + bp_hbp
        self.p_hr += sp_hr + bp_hr
        self.p_outs += sp_outs + bp_outs

    def finalize(self, *, min_box_coverage: float = DEFAULT_MIN_BOX_COVERAGE) -> TeamAggregateStats:
        gp = self.games_played
        if gp == 0:
            return TeamAggregateStats(games_played=0, box_games=0)

        coverage = self.box_games / gp
        allow_box_rates = self.box_games > 0 and coverage >= min_box_coverage
        if 0 < self.box_games < gp and coverage < min_box_coverage:
            logger.warning(
                "Partial boxscore coverage for team %d (%d/%d = %.1f%% < %.0f%%); "
                "nulling boxscore-derived rates (wOBA, FIP, K-BB%%) to avoid skewed stats.",
                self.team_id,
                self.box_games,
                gp,
                coverage * 100.0,
                min_box_coverage * 100.0,
            )

        ip = self.p_outs / 3.0
        woba = (self.woba_num / self.woba_den) if (allow_box_rates and self.woba_den > 0) else None
        pitch_fip = (
            (13.0 * self.p_hr + 3.0 * (self.p_bb + self.p_hbp) - 2.0 * self.p_so) / ip + FIP_CONSTANT
            if (allow_box_rates and ip > 0.0)
            else None
        )
        pitch_k_bb_pct = (
            ((self.p_so - self.p_bb) / self.p_bf)
            if (allow_box_rates and self.p_bf > 0)
            else None
        )

        return TeamAggregateStats(
            games_played=gp,
            box_games=self.box_games,
            win_pct=self.wins / gp,
            runs_per_game=self.runs_scored / gp,
            runs_allowed_per_game=self.runs_allowed / gp,
            run_diff_per_game=(self.runs_scored - self.runs_allowed) / gp,
            hits_per_game=(self.hits / self.hits_games) if self.hits_games > 0 else None,
            errors_per_game=(self.errors / self.errors_games) if self.errors_games > 0 else None,
            woba=woba,
            pitch_fip=pitch_fip,
            pitch_k_bb_pct=pitch_k_bb_pct,
        )


def derive_team_stats(
    teams: Sequence[Team],
    partition: GamePartition,
    boxscores: Mapping[int, GameBoxscore] | None = None,
    *,
    min_box_coverage: float = DEFAULT_MIN_BOX_COVERAGE,
) -> dict[int, TeamAggregateStats]:
    """Derive season-to-date batting, pitching, and defense aggregates strictly before `as_of_date`."""
    accumulators = {t.team_id: _TeamStatAccumulator(t.team_id) for t in teams}
    box_map = boxscores if boxscores is not None else {}

    for game in partition.completed_regular:
        winner_id, _ = game_winner_loser(game)
        home_id = game.home_team_id
        away_id = game.away_team_id
        assert home_id is not None and away_id is not None
        assert game.home_runs is not None and game.away_runs is not None

        h_acc = accumulators[home_id]
        a_acc = accumulators[away_id]
        h_acc.add_game_result(
            runs_scored=game.home_runs,
            runs_allowed=game.away_runs,
            won=(winner_id == home_id),
        )
        a_acc.add_game_result(
            runs_scored=game.away_runs,
            runs_allowed=game.home_runs,
            won=(winner_id == away_id),
        )

        box = box_map.get(game.game_pk)
        if box is not None:
            h_acc.add_boxscore(box, side="home")
            a_acc.add_boxscore(box, side="away")
        else:
            h_acc.add_linescore_fallback(hits=game.home_hits, errors=game.home_errors)
            a_acc.add_linescore_fallback(hits=game.away_hits, errors=game.away_errors)

    return {
        tid: accumulators[tid].finalize(min_box_coverage=min_box_coverage)
        for tid in sorted(accumulators.keys())
    }
