"""Verify web/src/types/schema.ts stays strictly in sync with docs/schema.json."""

from __future__ import annotations

import json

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
