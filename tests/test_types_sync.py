"""Verify web/src/types/schema.ts stays strictly in sync with docs/schema.json."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.sync_ts_types import (
    DEFAULT_OUTPUT_PATH,
    DEFAULT_SCHEMA_PATH,
    generate_typescript,
    main,
)


def test_typescript_types_match_schema_json() -> None:
    schema = json.loads(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    expected = generate_typescript(schema)
    actual = DEFAULT_OUTPUT_PATH.read_text(encoding="utf-8")
    assert actual == expected, (
        "web/src/types/schema.ts is out of sync with docs/schema.json. "
        "Run `python3 scripts/sync_ts_types.py` to regenerate."
    )


def test_sync_ts_types_cli_check_passes() -> None:
    assert main(["--check"]) == 0


def test_sync_ts_types_rejects_untyped_object_schema() -> None:
    bad_schema = {
        "$defs": {
            "Loose": {
                "type": "object",
                "required": ["blob"],
                "properties": {
                    "blob": {"type": "object"},
                },
            }
        }
    }
    with pytest.raises(ValueError, match="Untyped object schema"):
        generate_typescript(bad_schema)


def test_sync_ts_types_renders_typed_inline_nested_object() -> None:
    nested_schema = {
        "$defs": {
            "Outer": {
                "type": "object",
                "required": ["inner"],
                "properties": {
                    "inner": {
                        "type": "object",
                        "required": ["score"],
                        "properties": {
                            "score": {"type": "number"},
                            "note": {"type": "string"},
                        },
                    }
                },
            }
        }
    }
    ts = generate_typescript(nested_schema)
    assert "inner: {" in ts
    assert "score: number;" in ts
    assert "note?: string;" in ts


def test_sync_ts_types_cli_check_detects_drift_and_missing_file(tmp_path: Path) -> None:
    missing_output = tmp_path / "missing.ts"
    assert main(["--check", "--output", str(missing_output)]) == 1

    drifted_output = tmp_path / "drifted.ts"
    drifted_output.write_text("// stale\n", encoding="utf-8")
    assert main(["--check", "--output", str(drifted_output)]) == 1

    assert main(["--output", str(drifted_output)]) == 0
    assert main(["--check", "--output", str(drifted_output)]) == 0
