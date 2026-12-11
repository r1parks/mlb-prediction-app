"""JSON snapshot serialization, atomic index-last publishing, and offseason no-op guard."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Literal

from pipeline.export.validators import (
    PublishValidationError,
    validate_json_schema,
    validate_serialized_standings_conservation,
    validate_unrounded_games,
    validate_unrounded_standings,
)
from pipeline.ingest.normalize import Game, Team
from pipeline.sim.regular_season import SeasonSimulationResult
from pipeline.state import DerivedStandings, SeasonPhase, effective_upcoming_date
from pipeline.storage import (
    CACHE_CONTROL_INDEX,
    CACHE_CONTROL_SNAPSHOT,
    Storage,
    snapshot_games_key,
    snapshot_index_key,
    snapshot_standings_key,
)
from pipeline.team_stats import TeamAggregateStats

SnapshotOrigin = Literal["live", "backfill"]


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as YYYY-MM-DDTHH:MM:SSZ."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_revision(generated_at: str) -> str:
    """Convert ISO-8601 UTC timestamp '2027-06-15T09:00:00Z' -> '20270615T090000Z'."""
    normalized = generated_at.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized).astimezone(timezone.utc)
    return dt.strftime("%Y%m%dT%H%M%SZ")


def _round_prob(val: float) -> float:
    return round(float(val), 6)


def _round_strict_game_prob(val: float) -> float:
    rounded = round(float(val), 6)
    return min(max(rounded, 1e-6), 0.999999)


def _round_opt(val: float | None, digits: int) -> float | None:
    if val is None:
        return None
    return round(float(val), digits)


def _serialize_team_stats(stats: TeamAggregateStats) -> dict[str, Any]:
    return {
        "games_played": int(stats.games_played),
        "win_pct": _round_opt(stats.win_pct, 4),
        "runs_per_game": _round_opt(stats.runs_per_game, 3),
        "runs_allowed_per_game": _round_opt(stats.runs_allowed_per_game, 3),
        "run_diff_per_game": _round_opt(stats.run_diff_per_game, 3),
        "hits_per_game": _round_opt(stats.hits_per_game, 3),
        "errors_per_game": _round_opt(stats.errors_per_game, 3),
        "woba": _round_opt(stats.woba, 4),
        "pitch_fip": _round_opt(stats.pitch_fip, 3),
        "pitch_k_bb_pct": _round_opt(stats.pitch_k_bb_pct, 4),
    }


def build_standings_payload(
    standings: DerivedStandings,
    sim_result: SeasonSimulationResult,
    team_metrics: Mapping[int, Mapping[str, float]],
    *,
    generated_at: str,
    snapshot_origin: SnapshotOrigin,
    model_version: str,
    strength_ratings: Mapping[int, float],
    team_stats: Mapping[int, TeamAggregateStats],
) -> dict[str, Any]:
    """Validate unrounded standings and build schema-compliant standings.json payload."""
    validate_unrounded_standings(standings, sim_result, team_metrics, sim_result.season_phase)

    expected_ids = set(standings.records.keys())
    if set(strength_ratings.keys()) != expected_ids:
        missing = sorted(expected_ids - set(strength_ratings.keys()))
        extra = sorted(set(strength_ratings.keys()) - expected_ids)
        raise PublishValidationError(
            f"strength_ratings team IDs do not match standings (missing={missing}, extra={extra})"
        )
    if set(team_stats.keys()) != expected_ids:
        missing = sorted(expected_ids - set(team_stats.keys()))
        extra = sorted(set(team_stats.keys()) - expected_ids)
        raise PublishValidationError(
            f"team_stats team IDs do not match standings (missing={missing}, extra={extra})"
        )

    team_rows: list[dict[str, Any]] = []
    for tid, rec in standings.records.items():
        sim = sim_result.teams[tid]
        total_games = rec.wins + rec.losses + rec.remaining_games
        proj_wins = round(sim.proj_wins, 2)
        proj_losses = round(total_games - proj_wins, 2)
        raw_metrics = team_metrics.get(tid, {})
        serialized_metrics = {str(k): round(float(v), 2) for k, v in sorted(raw_metrics.items())}

        team_rows.append(
            {
                "team_id": rec.team.team_id,
                "abbr": rec.team.abbr,
                "name": rec.team.name,
                "league": rec.team.league,
                "division": rec.team.division,
                "wins": rec.wins,
                "losses": rec.losses,
                "remaining_games": rec.remaining_games,
                "run_diff": rec.run_diff,
                "strength_rating": _round_strict_game_prob(strength_ratings[tid]),
                "proj_wins": proj_wins,
                "proj_losses": proj_losses,
                "div_prob": _round_prob(sim.div_prob),
                "playoff_prob": _round_prob(sim.playoff_prob),
                "ws_prob": _round_prob(sim.ws_prob),
                "team_stats": _serialize_team_stats(team_stats[tid]),
                "model_metrics": serialized_metrics,
            }
        )

    team_rows.sort(key=lambda r: (-r["proj_wins"], -r["wins"], r["abbr"]))

    payload: dict[str, Any] = {
        "generated_at": generated_at,
        "as_of_date": standings.as_of_date,
        "season": standings.season,
        "season_phase": sim_result.season_phase,
        "snapshot_origin": snapshot_origin,
        "model_version": model_version,
        "teams": team_rows,
    }

    validate_json_schema(payload, "StandingsSnapshot")
    validate_serialized_standings_conservation(payload)
    return payload


def build_games_payload(
    upcoming_games: Sequence[Game],
    home_win_probs: Mapping[int, float],
    teams_by_id: Mapping[int, Team],
    *,
    as_of_date: str,
    season_phase: SeasonPhase,
    generated_at: str,
    snapshot_origin: SnapshotOrigin,
) -> dict[str, Any]:
    """Validate unrounded upcoming games and build schema-compliant games.json payload."""
    validate_unrounded_games(
        upcoming_games,
        home_win_probs,
        set(teams_by_id.keys()),
        season_phase,
    )

    game_rows: list[dict[str, Any]] = []
    for game in upcoming_games:
        assert game.home_team_id is not None and game.away_team_id is not None
        display_date = effective_upcoming_date(game, as_of_date)
        game_rows.append(
            {
                "game_pk": game.game_pk,
                "date": display_date,
                "game_datetime": game.game_datetime,
                "start_time_tbd": bool(game.start_time_tbd),
                "game_number": int(game.game_number),
                "home_team_id": game.home_team_id,
                "home_abbr": teams_by_id[game.home_team_id].abbr,
                "away_team_id": game.away_team_id,
                "away_abbr": teams_by_id[game.away_team_id].abbr,
                "home_win_prob": _round_strict_game_prob(home_win_probs[game.game_pk]),
            }
        )

    game_rows.sort(key=lambda g: (g["date"], g["game_datetime"], g["game_number"], g["game_pk"]))

    payload: dict[str, Any] = {
        "generated_at": generated_at,
        "as_of_date": as_of_date,
        "season_phase": season_phase,
        "snapshot_origin": snapshot_origin,
        "games": game_rows,
    }

    validate_json_schema(payload, "GamesSnapshot")
    return payload


def build_index_payload(
    existing_index: dict[str, Any] | None,
    *,
    as_of_date: str,
    generated_at: str,
) -> dict[str, Any]:
    """Merge `as_of_date` into snapshots/index.json and validate against SnapshotIndex."""
    prior_dates = set(existing_index.get("dates", [])) if existing_index else set()
    all_dates = sorted(prior_dates | {as_of_date})

    payload: dict[str, Any] = {
        "updated_at": generated_at,
        "latest_date": all_dates[-1],
        "latest_revision": format_revision(generated_at),
        "dates": all_dates,
    }
    validate_json_schema(payload, "SnapshotIndex")
    return payload


def _encode_json(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2) + "\n").encode("utf-8")


def read_snapshot_index(storage: Storage) -> dict[str, Any] | None:
    """Read snapshots/index.json from storage if present, else return None."""
    key = snapshot_index_key()
    if not storage.exists(key):
        return None
    return json.loads(storage.read_bytes(key).decode("utf-8"))


def existing_snapshot_origin(storage: Storage, as_of_date: str) -> str | None:
    """Return 'live' or 'backfill' if snapshots/{as_of_date}/standings.json exists, else None."""
    key = snapshot_standings_key(as_of_date)
    if not storage.exists(key):
        return None
    payload = json.loads(storage.read_bytes(key).decode("utf-8"))
    origin = payload.get("snapshot_origin")
    return str(origin) if isinstance(origin, str) else None


def publish_snapshot(
    storage: Storage,
    standings_payload: dict[str, Any],
    games_payload: dict[str, Any],
    *,
    generated_at: str,
) -> dict[str, Any]:
    """Write standings.json and games.json FIRST, then update snapshots/index.json LAST."""
    as_of_date = standings_payload["as_of_date"]
    if games_payload["as_of_date"] != as_of_date:
        raise ValueError(
            f"Mismatched as_of_date between standings ({as_of_date}) and games ({games_payload['as_of_date']})"
        )

    validate_json_schema(standings_payload, "StandingsSnapshot")
    validate_serialized_standings_conservation(standings_payload)
    validate_json_schema(games_payload, "GamesSnapshot")

    existing_index = read_snapshot_index(storage)
    index_payload = build_index_payload(
        existing_index,
        as_of_date=as_of_date,
        generated_at=generated_at,
    )

    # Atomic publish order (Section 2): daily snapshot files first, index.json strictly LAST.
    storage.write_bytes(
        snapshot_standings_key(as_of_date),
        _encode_json(standings_payload),
        content_type="application/json",
        cache_control=CACHE_CONTROL_SNAPSHOT,
    )
    storage.write_bytes(
        snapshot_games_key(as_of_date),
        _encode_json(games_payload),
        content_type="application/json",
        cache_control=CACHE_CONTROL_SNAPSHOT,
    )
    storage.write_bytes(
        snapshot_index_key(),
        _encode_json(index_payload),
        content_type="application/json",
        cache_control=CACHE_CONTROL_INDEX,
    )
    return index_payload


def should_skip_offseason_publish(
    storage: Storage,
    *,
    active_season: int,
    as_of_date: str,
    model_version: str,
) -> tuple[bool, str | None]:
    """Return (True, latest_date) when winter daily runs should no-op (Section 2 guard).

    Skips publishing duplicate winter dates once the completed season's final
    offseason snapshot (with `games: []` and matching `model_version`) is already
    at `latest_date` in `snapshots/index.json`. Explicit same-day reruns
    (`as_of_date == latest_date`) or earlier backfill dates (`as_of_date < latest_date`)
    are NOT skipped.
    """
    existing_index = read_snapshot_index(storage)
    if not existing_index:
        return (False, None)

    latest_date = existing_index.get("latest_date")
    if not isinstance(latest_date, str) or as_of_date <= latest_date:
        return (False, None)

    standings_key = snapshot_standings_key(latest_date)
    games_key = snapshot_games_key(latest_date)
    if not (storage.exists(standings_key) and storage.exists(games_key)):
        return (False, None)

    latest_standings = json.loads(storage.read_bytes(standings_key).decode("utf-8"))
    latest_games = json.loads(storage.read_bytes(games_key).decode("utf-8"))

    if (
        latest_standings.get("season") == active_season
        and latest_standings.get("season_phase") == "offseason"
        and latest_standings.get("model_version") == model_version
        and latest_games.get("games") == []
    ):
        return (True, latest_date)

    return (False, None)
