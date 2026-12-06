"""Unit tests validating docs/schema.json and realistic sample fixtures."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "docs" / "schema.json"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def root_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _validator_for(root_schema: dict[str, Any], def_name: str) -> Draft202012Validator:
    subschema = {
        "$schema": root_schema["$schema"],
        "$defs": root_schema["$defs"],
        "$ref": f"#/$defs/{def_name}",
    }
    return Draft202012Validator(subschema)


def _load_fixture(filename: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / filename).read_text(encoding="utf-8"))


def test_schema_is_valid_draft_2020_12(root_schema: dict[str, Any]) -> None:
    Draft202012Validator.check_schema(root_schema)


def test_sample_standings_validates(root_schema: dict[str, Any]) -> None:
    payload = _load_fixture("sample_standings.json")
    _validator_for(root_schema, "StandingsSnapshot").validate(payload)
    Draft202012Validator(root_schema).validate(payload)

    # Verify realistic fixture also honors Section 6 mathematical invariants.
    teams = payload["teams"]
    assert len(teams) == 30
    assert len({t["team_id"] for t in teams}) == 30

    divisions: dict[str, float] = {}
    leagues: dict[str, float] = {}
    for team in teams:
        total_games = team["wins"] + team["losses"] + team["remaining_games"]
        assert abs((team["proj_wins"] + team["proj_losses"]) - total_games) < 1e-6
        divisions[team["division"]] = divisions.get(team["division"], 0.0) + team["div_prob"]
        leagues[team["league"]] = leagues.get(team["league"], 0.0) + team["playoff_prob"]

    for div_sum in divisions.values():
        assert abs(div_sum - 1.0) <= 1e-4
    for league_sum in leagues.values():
        assert abs(league_sum - 6.0) <= 1e-4
    assert abs(sum(t["ws_prob"] for t in teams) - 1.0) <= 1e-4


def test_sample_games_validates(root_schema: dict[str, Any]) -> None:
    payload = _load_fixture("sample_games.json")
    _validator_for(root_schema, "GamesSnapshot").validate(payload)
    Draft202012Validator(root_schema).validate(payload)

    # Confirm doubleheader Game 2 with start_time_tbd=True is covered in fixture.
    dh_games = [g for g in payload["games"] if g["game_number"] == 2]
    assert len(dh_games) == 1
    assert dh_games[0]["start_time_tbd"] is True


def test_sample_games_allows_empty_list_in_offseason(root_schema: dict[str, Any]) -> None:
    payload = _load_fixture("sample_games.json")
    payload["season_phase"] = "offseason"
    payload["snapshot_origin"] = "backfill"
    payload["games"] = []
    _validator_for(root_schema, "GamesSnapshot").validate(payload)


def test_sample_index_validates(root_schema: dict[str, Any]) -> None:
    payload = _load_fixture("sample_index.json")
    _validator_for(root_schema, "SnapshotIndex").validate(payload)
    Draft202012Validator(root_schema).validate(payload)


@pytest.mark.parametrize(
    "missing_field",
    [
        "generated_at",
        "as_of_date",
        "season",
        "season_phase",
        "snapshot_origin",
        "model_version",
        "teams",
    ],
)
def test_standings_rejects_missing_top_level_field(
    root_schema: dict[str, Any], missing_field: str
) -> None:
    payload = _load_fixture("sample_standings.json")
    del payload[missing_field]
    with pytest.raises(ValidationError):
        _validator_for(root_schema, "StandingsSnapshot").validate(payload)


@pytest.mark.parametrize(
    "missing_team_field",
    ["remaining_games", "run_diff", "div_prob", "model_metrics"],
)
def test_standings_rejects_missing_team_field(
    root_schema: dict[str, Any], missing_team_field: str
) -> None:
    payload = _load_fixture("sample_standings.json")
    del payload["teams"][0][missing_team_field]
    with pytest.raises(ValidationError):
        _validator_for(root_schema, "StandingsSnapshot").validate(payload)


def test_standings_rejects_wrong_team_count(root_schema: dict[str, Any]) -> None:
    validator = _validator_for(root_schema, "StandingsSnapshot")

    too_few = _load_fixture("sample_standings.json")
    too_few["teams"].pop()
    with pytest.raises(ValidationError):
        validator.validate(too_few)

    too_many = _load_fixture("sample_standings.json")
    too_many["teams"].append(copy.deepcopy(too_many["teams"][0]))
    with pytest.raises(ValidationError):
        validator.validate(too_many)


def test_standings_rejects_invalid_enums_and_extra_fields(root_schema: dict[str, Any]) -> None:
    validator = _validator_for(root_schema, "StandingsSnapshot")

    bad_phase = _load_fixture("sample_standings.json")
    bad_phase["season_phase"] = "spring_training"
    with pytest.raises(ValidationError):
        validator.validate(bad_phase)

    bad_origin = _load_fixture("sample_standings.json")
    bad_origin["snapshot_origin"] = "manual"
    with pytest.raises(ValidationError):
        validator.validate(bad_origin)

    bad_metric = _load_fixture("sample_standings.json")
    bad_metric["teams"][0]["model_metrics"] = {"elo": "not-a-number"}
    with pytest.raises(ValidationError):
        validator.validate(bad_metric)

    extra_field = _load_fixture("sample_standings.json")
    extra_field["unexpected"] = True
    with pytest.raises(ValidationError):
        validator.validate(extra_field)


@pytest.mark.parametrize("bad_prob", [0.0, 1.0, -0.05, 1.05])
def test_games_rejects_out_of_bounds_home_win_prob(
    root_schema: dict[str, Any], bad_prob: float
) -> None:
    payload = _load_fixture("sample_games.json")
    payload["games"][0]["home_win_prob"] = bad_prob
    with pytest.raises(ValidationError):
        _validator_for(root_schema, "GamesSnapshot").validate(payload)


@pytest.mark.parametrize("missing_game_field", ["start_time_tbd", "game_number"])
def test_games_rejects_missing_required_game_fields(
    root_schema: dict[str, Any], missing_game_field: str
) -> None:
    payload = _load_fixture("sample_games.json")
    del payload["games"][0][missing_game_field]
    with pytest.raises(ValidationError):
        _validator_for(root_schema, "GamesSnapshot").validate(payload)


def test_games_rejects_invalid_game_number(root_schema: dict[str, Any]) -> None:
    validator = _validator_for(root_schema, "GamesSnapshot")

    for bad_num in (0, 3):
        payload = _load_fixture("sample_games.json")
        payload["games"][0]["game_number"] = bad_num
        with pytest.raises(ValidationError):
            validator.validate(payload)


def test_index_rejects_invalid_payloads(root_schema: dict[str, Any]) -> None:
    validator = _validator_for(root_schema, "SnapshotIndex")

    missing_rev = _load_fixture("sample_index.json")
    del missing_rev["latest_revision"]
    with pytest.raises(ValidationError):
        validator.validate(missing_rev)

    dup_dates = _load_fixture("sample_index.json")
    dup_dates["dates"] = ["2027-06-15", "2027-06-15"]
    with pytest.raises(ValidationError):
        validator.validate(dup_dates)

    empty_dates = _load_fixture("sample_index.json")
    empty_dates["dates"] = []
    with pytest.raises(ValidationError):
        validator.validate(empty_dates)

    bad_date = _load_fixture("sample_index.json")
    bad_date["latest_date"] = "06/15/2027"
    with pytest.raises(ValidationError):
        validator.validate(bad_date)
