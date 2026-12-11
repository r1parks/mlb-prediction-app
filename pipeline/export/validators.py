"""Pre-serialization publish invariants and JSON Schema validators (Section 6)."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, ValidationError

from pipeline.ingest.normalize import Game
from pipeline.sim.regular_season import SeasonSimulationResult
from pipeline.state import DerivedStandings, SeasonPhase

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SCHEMA_PATH = REPO_ROOT / "docs" / "schema.json"

PROB_TOLERANCE = 1e-4
EXPECTED_TEAM_COUNT = 30
EXPECTED_DIVISIONS = frozenset(
    {"AL East", "AL Central", "AL West", "NL East", "NL Central", "NL West"}
)


class PublishValidationError(ValueError):
    """Raised when an in-memory or serialized snapshot violates publish invariants."""


def _assert_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PublishValidationError(f"{label} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise PublishValidationError(f"{label} must be finite, got {value!r}")
    return fval


def validate_unrounded_standings(
    standings: DerivedStandings,
    sim_result: SeasonSimulationResult,
    team_metrics: Mapping[int, Mapping[str, float]],
    season_phase: SeasonPhase,
) -> None:
    """Validate all Section 6 standings publish invariants in memory on unrounded floats."""
    if len(standings.records) != EXPECTED_TEAM_COUNT:
        raise PublishValidationError(
            f"Expected {EXPECTED_TEAM_COUNT} unique MLB clubs, got {len(standings.records)}"
        )
    if set(standings.records.keys()) != set(sim_result.teams.keys()):
        raise PublishValidationError("Standings team IDs do not match simulation output team IDs")

    div_counts: dict[str, int] = defaultdict(int)
    div_prob_sums: dict[str, float] = defaultdict(float)
    league_counts: dict[str, int] = defaultdict(int)
    league_playoff_sums: dict[str, float] = defaultdict(float)
    ws_prob_sum = 0.0

    for tid, rec in standings.records.items():
        sim = sim_result.teams[tid]
        team = rec.team

        if rec.wins < 0 or rec.losses < 0 or rec.remaining_games < 0:
            raise PublishValidationError(
                f"Negative record counts for team {tid}: "
                f"W={rec.wins}, L={rec.losses}, rem={rec.remaining_games}"
            )

        proj_wins = _assert_finite(sim.proj_wins, f"team {tid} proj_wins")
        proj_losses = _assert_finite(sim.proj_losses, f"team {tid} proj_losses")
        div_prob = _assert_finite(sim.div_prob, f"team {tid} div_prob")
        playoff_prob = _assert_finite(sim.playoff_prob, f"team {tid} playoff_prob")
        ws_prob = _assert_finite(sim.ws_prob, f"team {tid} ws_prob")

        total_games = rec.wins + rec.losses + rec.remaining_games
        if abs((proj_wins + proj_losses) - total_games) > 1e-6:
            raise PublishValidationError(
                f"Schedule consistency failed for team {tid}: "
                f"proj_wins ({proj_wins}) + proj_losses ({proj_losses}) != total_games ({total_games})"
            )

        for name, prob in (
            ("div_prob", div_prob),
            ("playoff_prob", playoff_prob),
            ("ws_prob", ws_prob),
        ):
            if not (0.0 <= prob <= 1.0):
                raise PublishValidationError(f"team {tid} {name} out of [0, 1]: {prob}")

        if season_phase in ("postseason", "offseason"):
            if div_prob not in (0.0, 1.0):
                raise PublishValidationError(
                    f"team {tid} div_prob must lock to {{0.0, 1.0}} in {season_phase}, got {div_prob}"
                )
            if playoff_prob not in (0.0, 1.0):
                raise PublishValidationError(
                    f"team {tid} playoff_prob must lock to {{0.0, 1.0}} in {season_phase}, got {playoff_prob}"
                )

        metrics = team_metrics.get(tid, {})
        for k, v in metrics.items():
            _assert_finite(v, f"team {tid} model_metrics[{k!r}]")

        div_counts[team.division] += 1
        div_prob_sums[team.division] += div_prob
        league_counts[team.league] += 1
        league_playoff_sums[team.league] += playoff_prob
        ws_prob_sum += ws_prob

    if set(div_counts.keys()) != EXPECTED_DIVISIONS or any(c != 5 for c in div_counts.values()):
        raise PublishValidationError(f"Expected 5 clubs in each of 6 divisions, got {dict(div_counts)}")
    if league_counts.get("AL") != 15 or league_counts.get("NL") != 15:
        raise PublishValidationError(f"Expected 15 AL and 15 NL clubs, got {dict(league_counts)}")

    for div_name, total in div_prob_sums.items():
        if abs(total - 1.0) > PROB_TOLERANCE:
            raise PublishValidationError(
                f"Division {div_name} div_prob sum {total:.6f} outside 1.0 +/- {PROB_TOLERANCE}"
            )
    for league_name, total in league_playoff_sums.items():
        if abs(total - 6.0) > PROB_TOLERANCE:
            raise PublishValidationError(
                f"League {league_name} playoff_prob sum {total:.6f} outside 6.0 +/- {PROB_TOLERANCE}"
            )
    if abs(ws_prob_sum - 1.0) > PROB_TOLERANCE:
        raise PublishValidationError(
            f"World Series ws_prob sum {ws_prob_sum:.6f} outside 1.0 +/- {PROB_TOLERANCE}"
        )


def validate_unrounded_games(
    upcoming_games: Sequence[Game],
    home_win_probs: Mapping[int, float],
    valid_team_ids: set[int],
    season_phase: SeasonPhase,
) -> None:
    """Validate all Section 6 games.json publish invariants in memory."""
    if season_phase == "offseason" and len(upcoming_games) > 0:
        raise PublishValidationError(
            f"games.json must be empty in offseason, got {len(upcoming_games)} games"
        )

    seen_pks: set[int] = set()
    for game in upcoming_games:
        if game.game_pk in seen_pks:
            raise PublishValidationError(f"Duplicate game_pk in upcoming games: {game.game_pk}")
        seen_pks.add(game.game_pk)

        if (
            game.home_team_id is None
            or game.away_team_id is None
            or game.home_team_id not in valid_team_ids
            or game.away_team_id not in valid_team_ids
            or game.home_team_id == game.away_team_id
        ):
            raise PublishValidationError(
                f"Upcoming game {game.game_pk} has unresolved or invalid matchup: "
                f"{game.away_team_id} @ {game.home_team_id}"
            )

        if game.game_pk not in home_win_probs:
            raise PublishValidationError(f"Missing home_win_prob for game {game.game_pk}")
        prob = _assert_finite(home_win_probs[game.game_pk], f"game {game.game_pk} home_win_prob")
        if not (0.0 < prob < 1.0):
            raise PublishValidationError(
                f"game {game.game_pk} home_win_prob must satisfy 0.0 < p < 1.0, got {prob}"
            )


@lru_cache(maxsize=8)
def _load_schema_validator(schema_path: Path, def_name: str) -> Draft202012Validator:
    root = json.loads(schema_path.read_text(encoding="utf-8"))
    subschema = {
        "$schema": root["$schema"],
        "$defs": root["$defs"],
        "$ref": f"#/$defs/{def_name}",
    }
    return Draft202012Validator(subschema)


def validate_json_schema(
    payload: dict[str, Any],
    def_name: str,
    *,
    schema_path: Path | None = None,
) -> None:
    """Validate a serialized JSON dict against docs/schema.json#/$defs/{def_name}."""
    target = (schema_path if schema_path is not None else DEFAULT_SCHEMA_PATH).resolve()
    validator = _load_schema_validator(target, def_name)
    try:
        validator.validate(payload)
    except ValidationError as exc:
        raise PublishValidationError(
            f"JSON Schema validation failed for {def_name}: {exc.message}"
        ) from exc


_SCHEDULE_REQUIRED_STAT_FIELDS = (
    "win_pct",
    "runs_per_game",
    "runs_allowed_per_game",
    "run_diff_per_game",
)

_ALL_RATE_STAT_FIELDS = (
    "win_pct",
    "runs_per_game",
    "runs_allowed_per_game",
    "run_diff_per_game",
    "hits_per_game",
    "errors_per_game",
    "woba",
    "pitch_fip",
    "pitch_k_bb_pct",
)


def validate_serialized_standings_conservation(payload: dict[str, Any]) -> None:
    """Verify 6-decimal rounded standings JSON still satisfies +/-1e-4 conservation tolerances."""
    div_sums: dict[str, float] = defaultdict(float)
    league_sums: dict[str, float] = defaultdict(float)
    ws_sum = 0.0
    strength_sum = 0.0

    for team in payload["teams"]:
        total_games = team["wins"] + team["losses"] + team["remaining_games"]
        if abs((team["proj_wins"] + team["proj_losses"]) - total_games) > 1e-6:
            raise PublishValidationError(
                f"Post-rounding schedule sum mismatch for {team['abbr']}: "
                f"{team['proj_wins']} + {team['proj_losses']} != {total_games}"
            )
        sr = _assert_finite(team["strength_rating"], f"team {team['abbr']} strength_rating")
        if not (0.0 < sr < 1.0):
            raise PublishValidationError(
                f"team {team['abbr']} strength_rating must satisfy 0.0 < sr < 1.0, got {sr}"
            )
        strength_sum += sr

        ts = team["team_stats"]
        gp = int(ts["games_played"])
        if gp != team["wins"] + team["losses"]:
            raise PublishValidationError(
                f"team {team['abbr']} team_stats.games_played ({gp}) != wins + losses ({team['wins'] + team['losses']})"
            )
        for field_name in _ALL_RATE_STAT_FIELDS:
            val = ts.get(field_name)
            if gp == 0 and val is not None:
                raise PublishValidationError(
                    f"team {team['abbr']} team_stats.{field_name} must be null when games_played == 0, got {val}"
                )
            if gp > 0 and field_name in _SCHEDULE_REQUIRED_STAT_FIELDS and val is None:
                raise PublishValidationError(
                    f"team {team['abbr']} team_stats.{field_name} must be non-null when games_played > 0"
                )
            if val is not None:
                _assert_finite(val, f"team {team['abbr']} team_stats.{field_name}")

        div_sums[team["division"]] += team["div_prob"]
        league_sums[team["league"]] += team["playoff_prob"]
        ws_sum += team["ws_prob"]

    for div_name, total in div_sums.items():
        if abs(total - 1.0) > PROB_TOLERANCE:
            raise PublishValidationError(
                f"Post-rounding {div_name} div_prob sum {total:.6f} outside 1.0 +/- {PROB_TOLERANCE}"
            )
    for lg, total in league_sums.items():
        if abs(total - 6.0) > PROB_TOLERANCE:
            raise PublishValidationError(
                f"Post-rounding {lg} playoff_prob sum {total:.6f} outside 6.0 +/- {PROB_TOLERANCE}"
            )
    if abs(ws_sum - 1.0) > PROB_TOLERANCE:
        raise PublishValidationError(
            f"Post-rounding ws_prob sum {ws_sum:.6f} outside 1.0 +/- {PROB_TOLERANCE}"
        )
    mean_strength = strength_sum / len(payload["teams"])
    if abs(mean_strength - 0.5) > PROB_TOLERANCE:
        raise PublishValidationError(
            f"Post-rounding mean strength_rating {mean_strength:.6f} outside 0.5 +/- {PROB_TOLERANCE}"
        )
