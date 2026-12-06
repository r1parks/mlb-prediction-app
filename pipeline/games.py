"""Shared canonical game predicates, outcome extraction, and ordering helpers.

Keeping these definitions in one module guarantees that standings derivation,
Elo training, and walk-forward backtesting always agree on which games are
official completed games, how ties/malformed scores are handled, and the exact
chronological processing order.
"""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from pipeline.ingest.normalize import Game

POSTSEASON_GAME_TYPES: frozenset[str] = frozenset({"F", "D", "L", "W"})
EASTERN_TZ = ZoneInfo("America/New_York")


def game_winner_loser(game: Game) -> tuple[int, int]:
    """Return (winner_team_id, loser_team_id) for an official final game.

    Raises ValueError if team IDs are unresolved, scores are missing, or the
    game ended in a tie.
    """
    if game.home_team_id is None or game.away_team_id is None:
        raise ValueError(f"Final game {game.game_pk} has unresolved team IDs")
    if game.home_runs is None or game.away_runs is None:
        raise ValueError(f"Final game {game.game_pk} is missing final score")
    if game.home_runs == game.away_runs:
        raise ValueError(
            f"Final game {game.game_pk} ended in a tie ({game.home_runs}-{game.away_runs})"
        )
    if game.home_runs > game.away_runs:
        return (game.home_team_id, game.away_team_id)
    return (game.away_team_id, game.home_team_id)


def is_completed_regular_game(game: Game, *, as_of_date: str | None = None) -> bool:
    """Return True if `game` is an official final regular-season game (strictly < as_of_date).

    Validates outcome integrity via `game_winner_loser` so standings and models
    never silently diverge on malformed or tied official final records.
    """
    if game.game_type != "R" or game.status != "final" or game.completion_date is None:
        return False
    if as_of_date is not None and game.completion_date >= as_of_date:
        return False
    game_winner_loser(game)
    return True


def chronological_key(game: Game) -> tuple[int, str, str, str, int, int]:
    """Deterministic chronological ordering key for completed/scheduled games."""
    return (
        game.season,
        game.completion_date or game.date,
        game.date,
        game.game_datetime,
        game.game_number,
        game.game_pk,
    )


def utc_datetime_to_eastern_date(iso_datetime: str) -> str:
    """Convert an ISO-8601 timestamp (e.g. '2024-08-31T02:10:00Z') to US/Eastern YYYY-MM-DD."""
    normalized = iso_datetime.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(EASTERN_TZ).date().isoformat()
