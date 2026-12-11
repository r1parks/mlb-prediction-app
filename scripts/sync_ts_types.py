#!/usr/bin/env python3
"""Generate and verify TypeScript types from docs/schema.json.

Usage:
    python3 scripts/sync_ts_types.py          # Write web/src/types/schema.ts
    python3 scripts/sync_ts_types.py --check  # Exit non-zero if out of sync
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA_PATH = REPO_ROOT / "docs" / "schema.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "web" / "src" / "types" / "schema.ts"

HEADER = """/**
 * AUTO-GENERATED FROM docs/schema.json — DO NOT EDIT MANUALLY.
 * Run `python3 scripts/sync_ts_types.py` after modifying docs/schema.json.
 */
"""


def _format_jsdoc(description: str | None, indent: str = "") -> list[str]:
    if not description:
        return []
    return [f"{indent}/** {description} */"]


def _resolve_inline_object(prop: dict[str, Any], indent: str) -> str:
    properties = prop.get("properties")
    if isinstance(properties, dict) and properties:
        required = set(prop.get("required", []))
        child_indent = indent + "  "
        lines = ["{"]
        for prop_name, prop_schema in properties.items():
            lines.extend(_format_jsdoc(prop_schema.get("description"), indent=child_indent))
            optional = "" if prop_name in required else "?"
            ts_type = _resolve_type(prop_schema, indent=child_indent)
            lines.append(f"{child_indent}{prop_name}{optional}: {ts_type};")
        lines.append(f"{indent}}}")
        return "\n".join(lines)

    additional = prop.get("additionalProperties")
    if isinstance(additional, dict):
        return f"Record<string, {_resolve_type(additional, indent=indent)}>"

    raise ValueError(
        "Untyped object schema is not allowed (specify '$ref', non-empty 'properties', "
        f"or typed 'additionalProperties'): {prop!r}"
    )


def _resolve_type(prop: dict[str, Any], indent: str = "") -> str:
    if "$ref" in prop:
        ref: str = prop["$ref"]
        prefix = "#/$defs/"
        if not ref.startswith(prefix):
            raise ValueError(f"Unsupported $ref format: {ref!r}")
        return ref[len(prefix) :]

    if "enum" in prop:
        return " | ".join(json.dumps(val) for val in prop["enum"])

    schema_type = prop.get("type")
    if isinstance(schema_type, list):
        parts = [_resolve_type({**prop, "type": t}, indent=indent) for t in schema_type]
        return " | ".join(parts)
    if schema_type == "string":
        return "string"
    if schema_type in ("integer", "number"):
        return "number"
    if schema_type == "boolean":
        return "boolean"
    if schema_type == "null":
        return "null"
    if schema_type == "array":
        items = prop.get("items")
        if not isinstance(items, dict):
            raise ValueError(f"Array schema missing dict 'items': {prop!r}")
        item_ts = _resolve_type(items, indent=indent)
        if " | " in item_ts or "\n" in item_ts:
            return f"({item_ts})[]"
        return f"{item_ts}[]"
    if schema_type == "object":
        return _resolve_inline_object(prop, indent=indent)

    raise ValueError(f"Unsupported schema node: {prop!r}")


def _render_def(name: str, definition: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.extend(_format_jsdoc(definition.get("description")))

    if "enum" in definition:
        union = " | ".join(json.dumps(val) for val in definition["enum"])
        lines.append(f"export type {name} = {union};")
        return "\n".join(lines)

    schema_type = definition.get("type")
    if schema_type == "object" and "properties" in definition:
        required = set(definition.get("required", []))
        lines.append(f"export interface {name} {{")
        for prop_name, prop_schema in definition["properties"].items():
            lines.extend(_format_jsdoc(prop_schema.get("description"), indent="  "))
            optional = "" if prop_name in required else "?"
            ts_type = _resolve_type(prop_schema, indent="  ")
            lines.append(f"  {prop_name}{optional}: {ts_type};")
        lines.append("}")
        return "\n".join(lines)

    ts_type = _resolve_type(definition)
    lines.append(f"export type {name} = {ts_type};")
    return "\n".join(lines)


def generate_typescript(schema: dict[str, Any]) -> str:
    """Render TypeScript definitions from the $defs block of docs/schema.json."""
    defs = schema.get("$defs")
    if not isinstance(defs, dict) or not defs:
        raise ValueError("Schema must define a non-empty '$defs' object.")

    blocks = [HEADER.rstrip()]
    for name, definition in defs.items():
        blocks.append(_render_def(name, definition))

    return "\n\n".join(blocks) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schema",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help="Path to docs/schema.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to generated TypeScript types file",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the output file matches docs/schema.json without modifying it.",
    )
    args = parser.parse_args(argv)

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    expected = generate_typescript(schema)

    if args.check:
        if not args.output.is_file():
            print(f"ERROR: Missing generated types file: {args.output}", file=sys.stderr)
            return 1
        actual = args.output.read_text(encoding="utf-8")
        if actual != expected:
            print(
                f"ERROR: {args.output} is out of sync with {args.schema}. "
                "Run `python3 scripts/sync_ts_types.py` to regenerate.",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {args.output} is in sync with {args.schema}.")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(expected, encoding="utf-8")
    print(f"Wrote {args.output} from {args.schema}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
