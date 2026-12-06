"""Schedule & team normalization, anomaly handling, and Parquet archive I/O.

Canonical Game schema (persisted to archive/games_{year}.parquet):
    game_pk, season, date, completion_date, game_datetime, start_time_tbd,
    game_number, game_type, series_description, venue_id, home_team_id,
    away_team_id, status, home_runs, away_runs, home_hits, away_hits,
    home_errors, away_errors, innings, home_starter_id, away_starter_id
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from io import BytesIO
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.ingest.base import DEFAULT_GAME_TYPES, MLBDataProvider
from pipeline.storage import Storage, archive_games_key

LEAGUE_ID_TO_CODE: dict[int, str] = {
    103: "AL",
    104: "NL",
}

DIVISION_ID_TO_NAME: dict[int, str] = {
    201: "AL East",
    202: "AL Central",
    200: "AL West",
    204: "NL East",
    205: "NL Central",
    203: "NL West",
}

VALID_GAME_TYPES = frozenset({"R", "F", "D", "L", "W"})

# Canonical status priority when collapsing multiple occurrences of the same game_pk.
# Higher value wins; ties are broken by latest schedule bucket date.
_STATUS_PRIORITY: dict[str, int] = {
    "postponed": 0,
    "scheduled": 1,
    "suspended": 1,
    "in_progress": 1,
    "cancelled": 2,
    "final": 3,
}

_ACTIVE_TIEBREAK: dict[str, int] = {
    "scheduled": 0,
    "suspended": 1,
    "in_progress": 2,
}

GAMES_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("game_pk", pa.int64(), nullable=False),
        pa.field("season", pa.int32(), nullable=False),
        pa.field("date", pa.string(), nullable=False),
        pa.field("completion_date", pa.string(), nullable=True),
        pa.field("game_datetime", pa.string(), nullable=False),
        pa.field("start_time_tbd", pa.bool_(), nullable=False),
        pa.field("game_number", pa.int32(), nullable=False),
        pa.field("game_type", pa.string(), nullable=False),
        pa.field("series_description", pa.string(), nullable=False),
        pa.field("venue_id", pa.int64(), nullable=True),
        pa.field("home_team_id", pa.int64(), nullable=True),
        pa.field("away_team_id", pa.int64(), nullable=True),
        pa.field("status", pa.string(), nullable=False),
        pa.field("home_runs", pa.int32(), nullable=True),
        pa.field("away_runs", pa.int32(), nullable=True),
        pa.field("home_hits", pa.int32(), nullable=True),
        pa.field("away_hits", pa.int32(), nullable=True),
        pa.field("home_errors", pa.int32(), nullable=True),
        pa.field("away_errors", pa.int32(), nullable=True),
        pa.field("innings", pa.int32(), nullable=True),
        pa.field("home_starter_id", pa.int64(), nullable=True),
        pa.field("away_starter_id", pa.int64(), nullable=True),
    ]
)


@dataclass(frozen=True)
class Team:
    """Season-scoped MLB club metadata."""

    team_id: int
    abbr: str
    name: str
    league: str
    division: str
    season: int


@dataclass(frozen=True)
class Game:
    """Canonical normalized MLB game record persisted in Parquet archives."""

    game_pk: int
    season: int
    date: str
    completion_date: str | None
    game_datetime: str
    start_time_tbd: bool
    game_number: int
    game_type: str
    series_description: str
    venue_id: int | None
    home_team_id: int | None
    away_team_id: int | None
    status: str
    home_runs: int | None
    away_runs: int | None
    home_hits: int | None
    away_hits: int | None
    home_errors: int | None
    away_errors: int | None
    innings: int | None
    home_starter_id: int | None
    away_starter_id: int | None


def _normalize_league(league_obj: dict[str, Any]) -> str:
    league_id = league_obj.get("id")
    if isinstance(league_id, int) and league_id in LEAGUE_ID_TO_CODE:
        return LEAGUE_ID_TO_CODE[league_id]
    name = str(league_obj.get("name", ""))
    if "American" in name or name == "AL":
        return "AL"
    if "National" in name or name == "NL":
        return "NL"
    raise ValueError(f"Unrecognized MLB league: {league_obj!r}")


def _normalize_division(division_obj: dict[str, Any]) -> str:
    div_id = division_obj.get("id")
    if isinstance(div_id, int) and div_id in DIVISION_ID_TO_NAME:
        return DIVISION_ID_TO_NAME[div_id]
    name = str(division_obj.get("name", ""))
    name = name.replace("American League ", "AL ").replace("National League ", "NL ")
    if name in DIVISION_ID_TO_NAME.values():
        return name
    raise ValueError(f"Unrecognized MLB division: {division_obj!r}")


def normalize_teams(raw_teams_payload: dict[str, Any], season: int) -> list[Team]:
    """Normalize GET /teams?sportId=1&season={year} into sorted Team records."""
    teams: list[Team] = []
    for raw in raw_teams_payload.get("teams", []):
        sport_id = raw.get("sport", {}).get("id")
        if sport_id is not None and sport_id != 1:
            continue
        team_id = int(raw["id"])
        abbr = str(raw["abbreviation"]).strip().upper()
        name = str(raw["name"]).strip()
        league = _normalize_league(raw.get("league", {}))
        division = _normalize_division(raw.get("division", {}))
        teams.append(
            Team(
                team_id=team_id,
                abbr=abbr,
                name=name,
                league=league,
                division=division,
                season=int(raw.get("season", season)),
            )
        )

    teams.sort(key=lambda t: t.team_id)
    return teams


def normalize_game_status(status_obj: dict[str, Any]) -> str:
    """Map MLB status dict strictly via codedGameState / statusCode / detailedState.

    Never relies on abstractGameState == 'Final' alone, because MLB marks both
    Postponed ('D') and Cancelled ('C') games with abstractGameState == 'Final'.
    """
    coded = str(status_obj.get("codedGameState") or "").strip().upper()
    code = str(status_obj.get("statusCode") or "").strip().upper()
    detailed = str(status_obj.get("detailedState") or "").strip().lower()
    abstract = str(status_obj.get("abstractGameState") or "").strip().lower()

    if coded == "C" or code.startswith("C") or "cancel" in detailed:
        return "cancelled"
    if coded == "D" or code.startswith("D") or "postponed" in detailed:
        return "postponed"
    if coded in ("T", "U") or code.startswith(("T", "U")) or "suspended" in detailed:
        return "suspended"
    if coded in ("F", "O") or detailed.startswith(("final", "completed early", "game over")):
        return "final"
    if coded in ("I", "M", "N", "Q", "R") or abstract == "live":
        return "in_progress"
    if coded in ("S", "P") or abstract == "preview":
        return "scheduled"
    return "scheduled"


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _extract_team_id(
    side_obj: dict[str, Any],
    valid_team_ids: set[int] | None,
) -> int | None:
    team_obj = side_obj.get("team")
    if not isinstance(team_obj, dict):
        return None
    team_id = _optional_int(team_obj.get("id"))
    if team_id is None or team_id <= 0:
        return None
    if valid_team_ids is not None and team_id not in valid_team_ids:
        return None
    return team_id


def _extract_date_prefix(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) < 10:
        return None
    prefix = value[:10]
    if len(prefix) == 10 and prefix[4] == "-" and prefix[7] == "-":
        return prefix
    return None


def _parse_single_occurrence(
    bucket_date: str,
    raw_game: dict[str, Any],
    *,
    season: int,
    valid_team_ids: set[int] | None,
    all_occurrences: Sequence[tuple[str, dict[str, Any]]],
) -> Game:
    status_obj = raw_game.get("status", {})
    status = normalize_game_status(status_obj)

    # If a suspended game has a later scheduled resumption occurrence sharing game_pk
    # and is still non-final, preserve 'suspended' status so callers know it started.
    if status == "scheduled" and any(
        normalize_game_status(g.get("status", {})) == "suspended" for _, g in all_occurrences
    ):
        status = "suspended"

    official_date = _extract_date_prefix(raw_game.get("officialDate")) or bucket_date

    completion_date: str | None = None
    if status == "final":
        candidate_dates = [bucket_date]
        for occ_bucket, occ_raw in all_occurrences:
            if normalize_game_status(occ_raw.get("status", {})) == "final":
                candidate_dates.append(occ_bucket)
            resume_date = _extract_date_prefix(
                occ_raw.get("resumeGameDate") or occ_raw.get("resumeDate")
            )
            if resume_date is not None:
                candidate_dates.append(resume_date)
        completion_date = max(candidate_dates)

    teams_obj = raw_game.get("teams", {})
    home_side = teams_obj.get("home", {})
    away_side = teams_obj.get("away", {})

    linescore = raw_game.get("linescore") or {}
    ls_teams = linescore.get("teams") or {}
    ls_home = ls_teams.get("home") or {}
    ls_away = ls_teams.get("away") or {}

    home_runs = _optional_int(home_side.get("score"))
    if home_runs is None:
        home_runs = _optional_int(ls_home.get("runs"))

    away_runs = _optional_int(away_side.get("score"))
    if away_runs is None:
        away_runs = _optional_int(ls_away.get("runs"))

    home_hits = _optional_int(ls_home.get("hits"))
    away_hits = _optional_int(ls_away.get("hits"))
    home_errors = _optional_int(ls_home.get("errors"))
    away_errors = _optional_int(ls_away.get("errors"))
    innings = _optional_int(linescore.get("currentInning"))

    home_starter_id = _optional_int((home_side.get("probablePitcher") or {}).get("id"))
    away_starter_id = _optional_int((away_side.get("probablePitcher") or {}).get("id"))
    venue_id = _optional_int((raw_game.get("venue") or {}).get("id"))

    game_season = _optional_int(raw_game.get("season")) or season
    game_number = _optional_int(raw_game.get("gameNumber")) or 1

    return Game(
        game_pk=int(raw_game["gamePk"]),
        season=game_season,
        date=official_date,
        completion_date=completion_date,
        game_datetime=str(raw_game.get("gameDate") or ""),
        start_time_tbd=bool(status_obj.get("startTimeTBD", False)),
        game_number=game_number,
        game_type=str(raw_game.get("gameType") or "R"),
        series_description=str(raw_game.get("seriesDescription") or ""),
        venue_id=venue_id,
        home_team_id=_extract_team_id(home_side, valid_team_ids),
        away_team_id=_extract_team_id(away_side, valid_team_ids),
        status=status,
        home_runs=home_runs,
        away_runs=away_runs,
        home_hits=home_hits,
        away_hits=away_hits,
        home_errors=home_errors,
        away_errors=away_errors,
        innings=innings,
        home_starter_id=home_starter_id,
        away_starter_id=away_starter_id,
    )


def _select_authoritative_occurrence(
    occurrences: Sequence[tuple[str, dict[str, Any]]],
) -> tuple[str, dict[str, Any]]:
    def sort_key(item: tuple[str, dict[str, Any]]) -> tuple[int, str, int, str]:
        bucket_date, raw_game = item
        status = normalize_game_status(raw_game.get("status", {}))
        return (
            _STATUS_PRIORITY.get(status, 0),
            bucket_date,
            _ACTIVE_TIEBREAK.get(status, 0),
            str(raw_game.get("gameDate") or ""),
        )

    return max(occurrences, key=sort_key)


def normalize_schedule(
    raw_schedule_payload: dict[str, Any],
    *,
    season: int,
    valid_team_ids: Iterable[int] | None = None,
    allowed_game_types: Iterable[str] = VALID_GAME_TYPES,
) -> list[Game]:
    """Normalize a raw MLB /schedule response into deduplicated Game records.

    Handles:
    - Strict keying by game_pk (doubleheaders never collide).
    - Postponed games that already have a rescheduled replacement (same game_pk
      or explicit rescheduledFromDate match) are deduplicated so they are never
      double-counted.
    - Postponed games still awaiting a makeup date are retained with status='postponed'.
    - Suspended games resumed on a later date collapse to one record whose
      `date` is officialDate and `completion_date` is the resumption/final date.
    - Cancelled games are retained with status='cancelled' and completion_date=None.
    - Completed Early games are normalized as status='final'.
    """
    team_id_set = set(valid_team_ids) if valid_team_ids is not None else None
    allowed_types = set(allowed_game_types)

    occurrences_by_pk: dict[int, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for date_entry in raw_schedule_payload.get("dates", []):
        bucket_date = str(date_entry.get("date") or "")
        for raw_game in date_entry.get("games", []):
            game_type = str(raw_game.get("gameType") or "")
            if game_type not in allowed_types:
                continue
            game_pk = int(raw_game["gamePk"])
            occurrences_by_pk[game_pk].append((bucket_date, raw_game))

    # Track makeup games that explicitly reference a prior date (handles the rare
    # case where a replacement game was assigned a distinct game_pk).
    rescheduled_targets: set[tuple[str, str, int | None, int | None]] = set()
    chosen_by_pk: dict[int, tuple[str, dict[str, Any], list[tuple[str, dict[str, Any]]]]] = {}

    for game_pk, occs in occurrences_by_pk.items():
        bucket_date, chosen_raw = _select_authoritative_occurrence(occs)
        chosen_by_pk[game_pk] = (bucket_date, chosen_raw, occs)
        chosen_status = normalize_game_status(chosen_raw.get("status", {}))
        if chosen_status != "postponed":
            rescheduled_from = _extract_date_prefix(
                chosen_raw.get("rescheduledFromDate") or chosen_raw.get("rescheduledFrom")
            )
            if rescheduled_from is not None:
                teams_obj = chosen_raw.get("teams", {})
                h_id = _extract_team_id(teams_obj.get("home", {}), team_id_set)
                a_id = _extract_team_id(teams_obj.get("away", {}), team_id_set)
                rescheduled_targets.add((rescheduled_from, bucket_date, h_id, a_id))

    games: list[Game] = []
    for game_pk, (bucket_date, chosen_raw, occs) in chosen_by_pk.items():
        chosen_status = normalize_game_status(chosen_raw.get("status", {}))
        if chosen_status == "postponed":
            # Drop orphan postponed stub only if a distinct-gamePk makeup already exists.
            resched_date = _extract_date_prefix(
                chosen_raw.get("rescheduleGameDate") or chosen_raw.get("rescheduleDate")
            )
            if resched_date is not None:
                teams_obj = chosen_raw.get("teams", {})
                h_id = _extract_team_id(teams_obj.get("home", {}), team_id_set)
                a_id = _extract_team_id(teams_obj.get("away", {}), team_id_set)
                if (bucket_date, resched_date, h_id, a_id) in rescheduled_targets:
                    continue

        games.append(
            _parse_single_occurrence(
                bucket_date,
                chosen_raw,
                season=season,
                valid_team_ids=team_id_set,
                all_occurrences=occs,
            )
        )

    games.sort(key=lambda g: (g.date, g.game_datetime, g.game_number, g.game_pk))
    return games


def is_resolved_matchup(game: Game, valid_team_ids: set[int] | None = None) -> bool:
    """Return True iff both home_team_id and away_team_id are resolved MLB clubs."""
    if game.home_team_id is None or game.away_team_id is None:
        return False
    if game.home_team_id == game.away_team_id:
        return False
    if valid_team_ids is not None:
        return game.home_team_id in valid_team_ids and game.away_team_id in valid_team_ids
    return True


def filter_resolved_games(
    games: Sequence[Game],
    valid_team_ids: Iterable[int] | None = None,
) -> list[Game]:
    """Filter out postseason/schedule entries whose matchup teams are still TBD."""
    team_id_set = set(valid_team_ids) if valid_team_ids is not None else None
    return [g for g in games if is_resolved_matchup(g, team_id_set)]


def games_to_parquet_bytes(games: Sequence[Game]) -> bytes:
    """Serialize normalized Game records to Parquet bytes using the canonical schema."""
    columns: dict[str, list[Any]] = {field.name: [] for field in GAMES_PARQUET_SCHEMA}
    for game in games:
        row = asdict(game)
        for name in columns:
            columns[name].append(row[name])

    table = pa.table(columns, schema=GAMES_PARQUET_SCHEMA)
    buffer = BytesIO()
    pq.write_table(table, buffer, compression="snappy")
    return buffer.getvalue()


def parquet_bytes_to_games(data: bytes) -> list[Game]:
    """Deserialize Parquet bytes back into canonical Game records."""
    table = pq.read_table(BytesIO(data))
    rows = table.to_pylist()
    return [Game(**row) for row in rows]


def archive_season(
    season: int,
    provider: MLBDataProvider,
    storage: Storage,
    *,
    game_types: Sequence[str] = DEFAULT_GAME_TYPES,
) -> list[Game]:
    """Fetch, normalize, and persist archive/games_{season}.parquet via Storage."""
    raw_teams = provider.fetch_teams(season)
    teams = normalize_teams(raw_teams, season=season)
    valid_team_ids = {t.team_id for t in teams}

    raw_schedule = provider.fetch_schedule(season, game_types=game_types)
    games = normalize_schedule(
        raw_schedule,
        season=season,
        valid_team_ids=valid_team_ids,
        allowed_game_types=game_types,
    )

    parquet_bytes = games_to_parquet_bytes(games)
    storage.write_bytes(
        archive_games_key(season),
        parquet_bytes,
        content_type="application/octet-stream",
    )
    return games


def load_archived_season(season: int, storage: Storage) -> list[Game]:
    """Load archive/games_{season}.parquet from Storage into Game records."""
    raw_bytes = storage.read_bytes(archive_games_key(season))
    return parquet_bytes_to_games(raw_bytes)
