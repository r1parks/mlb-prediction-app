"""Time-travel (--as-of) game partitioning, schedule-derived standings, and season lifecycle.

This module is the single source of truth for reconstructing MLB standings,
tiebreaker matrices, and season_phase on any historical or live date with zero
lookahead leakage:
- A deduplicated game is completed before `as_of_date` iff `status == "final"`
  and `completion_date < as_of_date`.
- Remaining games are all non-cancelled deduplicated games not completed before
  `as_of_date` (covering future games, games on `as_of_date`, suspended games
  awaiting resumption, and postponed games awaiting a makeup date).
- Cancelled games are terminal and excluded from both completed and remaining sets.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal

from pipeline.games import (
    POSTSEASON_GAME_TYPES,
    chronological_key,
    game_winner_loser,
    utc_datetime_to_eastern_date,
)
from pipeline.ingest.boxscores import GameBoxscore
from pipeline.ingest.normalize import Game, Team, filter_resolved_games

logger = logging.getLogger(__name__)

PRESEASON_WINDOW_DAYS = 14
WILD_CARD_WINS_TO_CLINCH = 2
DIVISION_SERIES_WINS_TO_CLINCH = 3
LCS_WINS_TO_CLINCH = 4
WORLD_SERIES_WINS_TO_CLINCH = 4
UPCOMING_WINDOW_DAYS = 14
FIP_CONSTANT = 3.10

SeasonPhase = Literal["preseason", "regular_season", "postseason", "offseason"]


@dataclass(frozen=True)
class GamePartition:
    """Deterministic --as-of split of a season's deduplicated schedule."""

    as_of_date: str
    completed_regular: tuple[Game, ...]
    remaining_regular: tuple[Game, ...]
    cancelled_regular: tuple[Game, ...]
    completed_postseason: tuple[Game, ...]
    remaining_postseason: tuple[Game, ...]
    cancelled_postseason: tuple[Game, ...]


@dataclass(frozen=True)
class TeamRecord:
    """Schedule-derived regular-season standing and tiebreaker components for one club."""

    team: Team
    wins: int
    losses: int
    remaining_games: int
    runs_scored: int
    runs_allowed: int
    run_diff: int
    div_wins: int
    div_losses: int
    league_wins: int
    league_losses: int


@dataclass(frozen=True)
class DerivedStandings:
    """Complete schedule-derived standings and tiebreaker matrices as of a cutoff date."""

    as_of_date: str
    season: int
    records: dict[int, TeamRecord]
    h2h_wins: dict[tuple[int, int], int]

    def head_to_head(self, team_a: int, team_b: int) -> tuple[int, int]:
        """Return (wins by team_a over team_b, wins by team_b over team_a)."""
        return (self.h2h_wins.get((team_a, team_b), 0), self.h2h_wins.get((team_b, team_a), 0))

    def div_record(self, team_id: int) -> tuple[int, int]:
        """Return intradivision (wins, losses) for `team_id`."""
        rec = self.records[team_id]
        return (rec.div_wins, rec.div_losses)

    def league_record(self, team_id: int) -> tuple[int, int]:
        """Return intraleague (wins, losses) for `team_id`."""
        rec = self.records[team_id]
        return (rec.league_wins, rec.league_losses)


def _parse_iso_date(value: str) -> date:
    if not isinstance(value, str) or len(value) != 10:
        raise ValueError(f"Expected YYYY-MM-DD date string, got {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date: {value!r}") from exc


def partition_games_as_of(games: Sequence[Game], as_of_date: str) -> GamePartition:
    """Partition deduplicated season games strictly around `as_of_date` (YYYY-MM-DD)."""
    _parse_iso_date(as_of_date)

    seen_pks: set[int] = set()
    completed_r: list[Game] = []
    remaining_r: list[Game] = []
    cancelled_r: list[Game] = []
    completed_p: list[Game] = []
    remaining_p: list[Game] = []
    cancelled_p: list[Game] = []

    for game in games:
        if game.game_pk in seen_pks:
            raise ValueError(f"Duplicate game_pk in schedule input: {game.game_pk}")
        seen_pks.add(game.game_pk)

        is_regular = game.game_type == "R"
        is_postseason = game.game_type in POSTSEASON_GAME_TYPES
        if not (is_regular or is_postseason):
            continue

        if game.status == "cancelled":
            (cancelled_r if is_regular else cancelled_p).append(game)
            continue

        if (
            game.status == "final"
            and game.completion_date is not None
            and game.completion_date < as_of_date
        ):
            game_winner_loser(game)
            (completed_r if is_regular else completed_p).append(game)
        else:
            (remaining_r if is_regular else remaining_p).append(game)

    completed_r.sort(key=chronological_key)
    remaining_r.sort(key=lambda g: (g.date, g.game_datetime, g.game_number, g.game_pk))
    cancelled_r.sort(key=lambda g: (g.date, g.game_pk))

    completed_p.sort(key=chronological_key)
    remaining_p.sort(key=lambda g: (g.date, g.game_datetime, g.game_number, g.game_pk))
    cancelled_p.sort(key=lambda g: (g.date, g.game_pk))

    return GamePartition(
        as_of_date=as_of_date,
        completed_regular=tuple(completed_r),
        remaining_regular=tuple(remaining_r),
        cancelled_regular=tuple(cancelled_r),
        completed_postseason=tuple(completed_p),
        remaining_postseason=tuple(remaining_p),
        cancelled_postseason=tuple(cancelled_p),
    )


def derive_standings(teams: Sequence[Team], partition: GamePartition) -> DerivedStandings:
    """Derive W-L, run_diff, remaining_games, and H2H/division/league tiebreaker matrices."""
    if not teams:
        raise ValueError("teams must be non-empty")

    teams_by_id: dict[int, Team] = {}
    seasons: set[int] = set()
    for team in teams:
        if team.team_id in teams_by_id:
            raise ValueError(f"Duplicate team_id in teams: {team.team_id}")
        teams_by_id[team.team_id] = team
        seasons.add(team.season)
    if len(seasons) != 1:
        raise ValueError(f"Expected all teams from a single season, got {sorted(seasons)}")
    season = next(iter(seasons))

    wins: dict[int, int] = {tid: 0 for tid in teams_by_id}
    losses: dict[int, int] = {tid: 0 for tid in teams_by_id}
    remaining: dict[int, int] = {tid: 0 for tid in teams_by_id}
    runs_scored: dict[int, int] = {tid: 0 for tid in teams_by_id}
    runs_allowed: dict[int, int] = {tid: 0 for tid in teams_by_id}
    div_wins: dict[int, int] = {tid: 0 for tid in teams_by_id}
    div_losses: dict[int, int] = {tid: 0 for tid in teams_by_id}
    league_wins: dict[int, int] = {tid: 0 for tid in teams_by_id}
    league_losses: dict[int, int] = {tid: 0 for tid in teams_by_id}
    h2h_wins: defaultdict[tuple[int, int], int] = defaultdict(int)

    for game in partition.completed_regular:
        winner_id, loser_id = game_winner_loser(game)
        if winner_id not in teams_by_id or loser_id not in teams_by_id:
            raise ValueError(
                f"Completed game {game.game_pk} references unknown team_id "
                f"({game.home_team_id}, {game.away_team_id})"
            )
        home_id = game.home_team_id
        away_id = game.away_team_id
        assert home_id is not None and away_id is not None
        assert game.home_runs is not None and game.away_runs is not None

        wins[winner_id] += 1
        losses[loser_id] += 1
        h2h_wins[(winner_id, loser_id)] += 1

        runs_scored[home_id] += game.home_runs
        runs_allowed[home_id] += game.away_runs
        runs_scored[away_id] += game.away_runs
        runs_allowed[away_id] += game.home_runs

        winner_team = teams_by_id[winner_id]
        loser_team = teams_by_id[loser_id]
        if winner_team.division == loser_team.division:
            div_wins[winner_id] += 1
            div_losses[loser_id] += 1
        if winner_team.league == loser_team.league:
            league_wins[winner_id] += 1
            league_losses[loser_id] += 1

    for game in partition.remaining_regular:
        if game.home_team_id is None or game.away_team_id is None:
            raise ValueError(f"Remaining regular-season game {game.game_pk} has unresolved team IDs")
        if game.home_team_id not in teams_by_id or game.away_team_id not in teams_by_id:
            raise ValueError(
                f"Remaining game {game.game_pk} references unknown team_id "
                f"({game.home_team_id}, {game.away_team_id})"
            )
        remaining[game.home_team_id] += 1
        remaining[game.away_team_id] += 1

    records = {
        tid: TeamRecord(
            team=team,
            wins=wins[tid],
            losses=losses[tid],
            remaining_games=remaining[tid],
            runs_scored=runs_scored[tid],
            runs_allowed=runs_allowed[tid],
            run_diff=runs_scored[tid] - runs_allowed[tid],
            div_wins=div_wins[tid],
            div_losses=div_losses[tid],
            league_wins=league_wins[tid],
            league_losses=league_losses[tid],
        )
        for tid, team in sorted(teams_by_id.items())
    }

    return DerivedStandings(
        as_of_date=partition.as_of_date,
        season=season,
        records=records,
        h2h_wins=dict(h2h_wins),
    )


@dataclass(frozen=True)
class TeamAggregateStats:
    """Season-to-date aggregate team stats derived strictly from completed regular-season games."""

    games_played: int
    win_pct: float | None = None
    runs_per_game: float | None = None
    runs_allowed_per_game: float | None = None
    run_diff_per_game: float | None = None
    hits_per_game: float | None = None
    errors_per_game: float | None = None
    woba: float | None = None
    pitch_fip: float | None = None
    pitch_k_bb_pct: float | None = None


def derive_team_stats(
    teams: Sequence[Team],
    partition: GamePartition,
    boxscores: Mapping[int, GameBoxscore] | None = None,
) -> dict[int, TeamAggregateStats]:
    """Derive season-to-date batting, pitching, and defense aggregates strictly before `as_of_date`.

    All rate fields are `None` when a club has `games_played == 0` (preseason).
    Boxscore-only rates (`woba`, `pitch_fip`, `pitch_k_bb_pct`) are `None` if no
    boxscore counting stats are available for the completed games.
    """
    team_ids = sorted({t.team_id for t in teams})
    box_map = boxscores if boxscores is not None else {}

    gp: dict[int, int] = {tid: 0 for tid in team_ids}
    wins: dict[int, int] = {tid: 0 for tid in team_ids}
    rs: dict[int, int] = {tid: 0 for tid in team_ids}
    ra: dict[int, int] = {tid: 0 for tid in team_ids}
    hits: dict[int, int] = {tid: 0 for tid in team_ids}
    hits_games: dict[int, int] = {tid: 0 for tid in team_ids}
    errors: dict[int, int] = {tid: 0 for tid in team_ids}
    errors_games: dict[int, int] = {tid: 0 for tid in team_ids}

    # Boxscore batting accumulators (for wOBA)
    woba_num: dict[int, float] = {tid: 0.0 for tid in team_ids}
    woba_den: dict[int, int] = {tid: 0 for tid in team_ids}

    # Boxscore pitching accumulators (starter + bullpen combined for FIP & K-BB%)
    p_bf: dict[int, int] = {tid: 0 for tid in team_ids}
    p_so: dict[int, int] = {tid: 0 for tid in team_ids}
    p_bb: dict[int, int] = {tid: 0 for tid in team_ids}
    p_hbp: dict[int, int] = {tid: 0 for tid in team_ids}
    p_hr: dict[int, int] = {tid: 0 for tid in team_ids}
    p_outs: dict[int, int] = {tid: 0 for tid in team_ids}

    for game in partition.completed_regular:
        winner_id, _ = game_winner_loser(game)
        home_id = game.home_team_id
        away_id = game.away_team_id
        assert home_id is not None and away_id is not None
        assert game.home_runs is not None and game.away_runs is not None

        gp[home_id] += 1
        gp[away_id] += 1
        wins[winner_id] += 1
        rs[home_id] += game.home_runs
        ra[home_id] += game.away_runs
        rs[away_id] += game.away_runs
        ra[away_id] += game.home_runs

        box = box_map.get(game.game_pk)

        # Hits & Errors: prefer boxscore when present, otherwise use schedule linescore fields.
        if box is not None:
            hits[home_id] += box.home_bat_h
            hits_games[home_id] += 1
            hits[away_id] += box.away_bat_h
            hits_games[away_id] += 1
            errors[home_id] += box.home_fld_errors
            errors_games[home_id] += 1
            errors[away_id] += box.away_fld_errors
            errors_games[away_id] += 1

            # Batting wOBA counting stats
            for tid, ab, h, b2, b3, hr, bb, ibb, hbp, sf in (
                (
                    home_id,
                    box.home_bat_ab,
                    box.home_bat_h,
                    box.home_bat_2b,
                    box.home_bat_3b,
                    box.home_bat_hr,
                    box.home_bat_bb,
                    box.home_bat_ibb,
                    box.home_bat_hbp,
                    box.home_bat_sf,
                ),
                (
                    away_id,
                    box.away_bat_ab,
                    box.away_bat_h,
                    box.away_bat_2b,
                    box.away_bat_3b,
                    box.away_bat_hr,
                    box.away_bat_bb,
                    box.away_bat_ibb,
                    box.away_bat_hbp,
                    box.away_bat_sf,
                ),
            ):
                ubb = max(0, bb - ibb)
                singles = max(0, h - b2 - b3 - hr)
                woba_num[tid] += (
                    0.69 * ubb
                    + 0.72 * hbp
                    + 0.89 * singles
                    + 1.27 * b2
                    + 1.62 * b3
                    + 2.10 * hr
                )
                woba_den[tid] += ab + ubb + sf + hbp

            # Team Pitching (starters + bullpen combined)
            for tid, sp_bf, bp_bf, sp_so, bp_so, sp_bb, bp_bb, sp_hbp, bp_hbp, sp_hr, bp_hr, sp_outs, bp_outs in (
                (
                    home_id,
                    box.home_sp_bf, box.home_bp_bf,
                    box.home_sp_so, box.home_bp_so,
                    box.home_sp_bb, box.home_bp_bb,
                    box.home_sp_hbp, box.home_bp_hbp,
                    box.home_sp_hr, box.home_bp_hr,
                    box.home_sp_outs, box.home_bp_outs,
                ),
                (
                    away_id,
                    box.away_sp_bf, box.away_bp_bf,
                    box.away_sp_so, box.away_bp_so,
                    box.away_sp_bb, box.away_bp_bb,
                    box.away_sp_hbp, box.away_bp_hbp,
                    box.away_sp_hr, box.away_bp_hr,
                    box.away_sp_outs, box.away_bp_outs,
                ),
            ):
                p_bf[tid] += sp_bf + bp_bf
                p_so[tid] += sp_so + bp_so
                p_bb[tid] += sp_bb + bp_bb
                p_hbp[tid] += sp_hbp + bp_hbp
                p_hr[tid] += sp_hr + bp_hr
                p_outs[tid] += sp_outs + bp_outs
        else:
            if game.home_hits is not None:
                hits[home_id] += game.home_hits
                hits_games[home_id] += 1
            if game.away_hits is not None:
                hits[away_id] += game.away_hits
                hits_games[away_id] += 1
            if game.home_errors is not None:
                errors[home_id] += game.home_errors
                errors_games[home_id] += 1
            if game.away_errors is not None:
                errors[away_id] += game.away_errors
                errors_games[away_id] += 1

    out: dict[int, TeamAggregateStats] = {}
    for tid in team_ids:
        g_cnt = gp[tid]
        if g_cnt == 0:
            out[tid] = TeamAggregateStats(games_played=0)
            continue

        ip = p_outs[tid] / 3.0
        out[tid] = TeamAggregateStats(
            games_played=g_cnt,
            win_pct=wins[tid] / g_cnt,
            runs_per_game=rs[tid] / g_cnt,
            runs_allowed_per_game=ra[tid] / g_cnt,
            run_diff_per_game=(rs[tid] - ra[tid]) / g_cnt,
            hits_per_game=(hits[tid] / hits_games[tid]) if hits_games[tid] > 0 else None,
            errors_per_game=(errors[tid] / errors_games[tid]) if errors_games[tid] > 0 else None,
            woba=(woba_num[tid] / woba_den[tid]) if woba_den[tid] > 0 else None,
            pitch_fip=(
                (13.0 * p_hr[tid] + 3.0 * (p_bb[tid] + p_hbp[tid]) - 2.0 * p_so[tid]) / ip + FIP_CONSTANT
                if ip > 0.0
                else None
            ),
            pitch_k_bb_pct=((p_so[tid] - p_bb[tid]) / p_bf[tid]) if p_bf[tid] > 0 else None,
        )
    return out


def get_opening_day(games: Sequence[Game]) -> str:
    """Return the earliest non-cancelled regular-season game date (YYYY-MM-DD)."""
    dates = [g.date for g in games if g.game_type == "R" and g.status != "cancelled"]
    if not dates:
        raise ValueError("Cannot determine Opening Day: no non-cancelled regular-season games found")
    return min(dates)


def select_active_season(
    as_of_date: str,
    opening_day_of_calendar_year: str,
    *,
    preseason_window_days: int = PRESEASON_WINDOW_DAYS,
) -> int:
    """Select active MLB season year Y vs Y-1 using the 14-day preseason window rule."""
    as_of = _parse_iso_date(as_of_date)
    opening_day = _parse_iso_date(opening_day_of_calendar_year)
    if opening_day.year != as_of.year:
        raise ValueError(
            f"opening_day_of_calendar_year ({opening_day_of_calendar_year}) must belong "
            f"to calendar year {as_of.year}"
        )
    window_start = opening_day - timedelta(days=preseason_window_days)
    return as_of.year if as_of >= window_start else as_of.year - 1


def world_series_winner(completed_postseason: Sequence[Game]) -> int | None:
    """Return the winning team_id once a club reaches 4 World Series wins, else None."""
    ws_wins: Counter[int] = Counter()
    for game in completed_postseason:
        if game.game_type != "W":
            continue
        winner_id, _ = game_winner_loser(game)
        ws_wins[winner_id] += 1
        if ws_wins[winner_id] >= WORLD_SERIES_WINS_TO_CLINCH:
            return winner_id
    return None


def is_world_series_decided(completed_postseason: Sequence[Game]) -> bool:
    """Return True iff the World Series has been clinched before `as_of_date`."""
    return world_series_winner(completed_postseason) is not None


def is_season_archive_complete(games: Sequence[Game]) -> bool:
    """Return True iff `games` represents a fully finished MLB season (R + clinched WS).

    Returns False for any mid-season or unplayed schedule where regular-season games
    remain non-final/non-cancelled or the World Series is not yet decided.
    """
    final_regular = 0
    final_postseason: list[Game] = []
    for game in games:
        if game.game_type == "R":
            if game.status == "final":
                final_regular += 1
            elif game.status != "cancelled":
                return False
        elif game.game_type in POSTSEASON_GAME_TYPES and game.status == "final":
            final_postseason.append(game)

    return final_regular > 0 and is_world_series_decided(final_postseason)


def determine_season_phase(
    partition: GamePartition,
    *,
    opening_day: str | None = None,
    preseason_window_days: int = PRESEASON_WINDOW_DAYS,
) -> SeasonPhase:
    """Determine canonical season_phase strictly from partitioned schedule state."""
    all_non_cancelled_r = partition.completed_regular + partition.remaining_regular
    if not all_non_cancelled_r:
        raise ValueError("Cannot determine season_phase: schedule has no regular-season games")

    as_of = _parse_iso_date(partition.as_of_date)
    eff_opening_day = _parse_iso_date(
        opening_day if opening_day is not None else min(g.date for g in all_non_cancelled_r)
    )

    if len(partition.completed_regular) == 0:
        if as_of < eff_opening_day - timedelta(days=preseason_window_days):
            return "offseason"
        return "preseason"

    if len(partition.remaining_regular) > 0:
        if len(partition.completed_postseason) > 0 and all(
            g.status == "postponed" and g.date < partition.as_of_date
            for g in partition.remaining_regular
        ):
            stale_pks = [g.game_pk for g in partition.remaining_regular]
            logger.warning(
                "Advancing past regular_season on %s despite stale un-cancelled postponed "
                "regular-season game(s) %s because %d postseason game(s) have already completed.",
                partition.as_of_date,
                stale_pks,
                len(partition.completed_postseason),
            )
        else:
            return "regular_season"

    if is_world_series_decided(partition.completed_postseason):
        return "offseason"

    return "postseason"


def effective_upcoming_date(game: Game, as_of_date: str) -> str:
    """Return the local MLB schedule date on which a remaining game is due to be played.

    For normal games this is `game.date` (`officialDate`). For a suspended game
    resumed on a later day (`game.date < as_of_date`):
    - In backfills (finalized archives), `game.completion_date` is the exact local
      resumption date.
    - In live runs (`status == "suspended"`, `completion_date is None`), convert
      `game.game_datetime` (UTC) to US/Eastern local schedule date so West Coast
      night resumptions (e.g. 7:10 PM PT = 02:10Z next day) stay on their real date.
    """
    if game.date < as_of_date:
        if game.completion_date is not None:
            return game.completion_date
        if game.status == "suspended" and game.game_datetime:
            return utc_datetime_to_eastern_date(game.game_datetime)
    return game.date


def filter_knowable_postseason_games(partition: GamePartition) -> list[Game]:
    """Filter `partition.remaining_postseason` to matchups already knowable on `as_of_date`.

    Prevents archived backfill snapshots from leaking future DS, LCS, or World Series
    opponents before the feeding postseason series have actually clinched in
    `partition.completed_postseason`.
    """
    all_postseason = partition.completed_postseason + partition.remaining_postseason

    wc_participants: set[int] = set()
    for game in all_postseason:
        if game.game_type == "F":
            if game.home_team_id is not None:
                wc_participants.add(game.home_team_id)
            if game.away_team_id is not None:
                wc_participants.add(game.away_team_id)

    round_wins: dict[str, Counter[int]] = {
        "F": Counter(),
        "D": Counter(),
        "L": Counter(),
        "W": Counter(),
    }
    for game in partition.completed_postseason:
        if game.game_type not in round_wins:
            continue
        winner_id, _ = game_winner_loser(game)
        round_wins[game.game_type][winner_id] += 1

    wc_winners = {t for t, w in round_wins["F"].items() if w >= WILD_CARD_WINS_TO_CLINCH}
    ds_winners = {t for t, w in round_wins["D"].items() if w >= DIVISION_SERIES_WINS_TO_CLINCH}
    lcs_winners = {t for t, w in round_wins["L"].items() if w >= LCS_WINS_TO_CLINCH}

    knowable: list[Game] = []
    for game in partition.remaining_postseason:
        h, a = game.home_team_id, game.away_team_id
        if h is None or a is None:
            continue

        if game.game_type == "F":
            knowable.append(game)
        elif game.game_type == "D":
            # Bye clubs are not in wc_participants; any WC participant must already have clinched F.
            if (h not in wc_participants or h in wc_winners) and (
                a not in wc_participants or a in wc_winners
            ):
                knowable.append(game)
        elif game.game_type == "L":
            if h in ds_winners and a in ds_winners:
                knowable.append(game)
        elif game.game_type == "W":
            if h in lcs_winners and a in lcs_winners:
                knowable.append(game)

    return knowable


def get_upcoming_window_games(
    partition: GamePartition,
    season_phase: SeasonPhase,
    *,
    window_days: int = UPCOMING_WINDOW_DAYS,
    valid_team_ids: Iterable[int] | None = None,
) -> list[Game]:
    """Return resolved, knowable upcoming games within [as_of_date, as_of_date + window_days - 1]."""
    if window_days < 1:
        raise ValueError("window_days must be >= 1")
    if season_phase == "offseason":
        return []

    start_date = _parse_iso_date(partition.as_of_date)
    end_date = start_date + timedelta(days=window_days - 1)
    start_str = start_date.isoformat()
    end_str = end_date.isoformat()

    pool: Sequence[Game] = (
        filter_knowable_postseason_games(partition)
        if season_phase == "postseason"
        else partition.remaining_regular
    )
    resolved = filter_resolved_games(pool, valid_team_ids=valid_team_ids)

    windowed: list[tuple[str, Game]] = []
    for game in resolved:
        eff_date = effective_upcoming_date(game, start_str)
        if start_str <= eff_date <= end_str:
            windowed.append((eff_date, game))

    windowed.sort(key=lambda pair: (pair[0], pair[1].game_datetime, pair[1].game_number, pair[1].game_pk))
    return [game for _, game in windowed]


def parse_mlb_standings_reference(raw_standings: dict[str, Any]) -> dict[int, tuple[int, int, int]]:
    """Parse MLB GET /standings response into {team_id: (wins, losses, run_diff)}.

    Used strictly as an external validation reference in automated tests.
    """
    result: dict[int, tuple[int, int, int]] = {}
    for record in raw_standings.get("records", []):
        for team_record in record.get("teamRecords", []):
            team_id = int(team_record["team"]["id"])
            result[team_id] = (
                int(team_record["wins"]),
                int(team_record["losses"]),
                int(team_record["runDifferential"]),
            )
    return result
