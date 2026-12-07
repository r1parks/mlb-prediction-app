"""Unit tests for scripts/seed_r2.py (index-last upload order, headers, skip-existing)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.storage import (
    CACHE_CONTROL_INDEX,
    CACHE_CONTROL_SNAPSHOT,
    Storage,
)
from scripts.seed_r2 import main as seed_main
from scripts.seed_r2 import seed_storage


class _RecordingStorage(Storage):
    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.writes: list[tuple[str, str | None, str | None]] = []

    def read_bytes(self, key: str) -> bytes:
        if key not in self.store:
            raise FileNotFoundError(key)
        return self.store[key]

    def write_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str | None = None,
        cache_control: str | None = None,
    ) -> None:
        self.store[key] = data
        self.writes.append((key, content_type, cache_control))

    def exists(self, key: str) -> bool:
        return key in self.store


def _populate_local_bucket(root: Path) -> None:
    (root / "archive").mkdir(parents=True)
    (root / "archive" / "games_2025.parquet").write_bytes(b"PAR1-2025")
    (root / "archive" / "games_2026.parquet").write_bytes(b"PAR1-2026")

    for d in ("2026-03-25", "2026-03-26"):
        snap_dir = root / "snapshots" / d
        snap_dir.mkdir(parents=True)
        (snap_dir / "standings.json").write_text(
            json.dumps({"as_of_date": d}), encoding="utf-8"
        )
        (snap_dir / "games.json").write_text(
            json.dumps({"as_of_date": d, "games": []}), encoding="utf-8"
        )

    index_payload = {
        "updated_at": "2026-03-26T09:00:00Z",
        "latest_date": "2026-03-26",
        "latest_revision": "20260326T090000Z",
        "dates": ["2026-03-25", "2026-03-26"],
    }
    (root / "snapshots" / "index.json").write_text(
        json.dumps(index_payload), encoding="utf-8"
    )


def test_seed_storage_writes_index_strictly_last_with_expected_headers(tmp_path: Path) -> None:
    _populate_local_bucket(tmp_path)
    target = _RecordingStorage()

    uploaded, skipped = seed_storage(tmp_path, target, workers=4)
    assert uploaded == 7  # 2 parquet + 4 dated json + 1 index.json
    assert skipped == 0

    # snapshots/index.json must be the final write so live clients never see partial state.
    assert target.writes[-1] == (
        "snapshots/index.json",
        "application/json",
        CACHE_CONTROL_INDEX,
    )

    headers_by_key = {k: (ct, cc) for k, ct, cc in target.writes}
    assert headers_by_key["archive/games_2025.parquet"] == ("application/octet-stream", None)
    assert headers_by_key["snapshots/2026-03-25/standings.json"] == (
        "application/json",
        CACHE_CONTROL_SNAPSHOT,
    )
    assert headers_by_key["snapshots/2026-03-26/games.json"] == (
        "application/json",
        CACHE_CONTROL_SNAPSHOT,
    )


def test_seed_storage_skip_existing_and_dry_run(tmp_path: Path) -> None:
    _populate_local_bucket(tmp_path)
    target = _RecordingStorage()

    # Dry run performs zero writes.
    uploaded, skipped = seed_storage(tmp_path, target, dry_run=True, workers=2)
    assert uploaded == 7
    assert skipped == 0
    assert target.writes == []

    # First full seed, then second seed with --skip-existing only refreshes index.json.
    assert seed_main(["--source-dir", str(tmp_path), "--workers", "2"], storage=target) == 0
    target.writes.clear()

    uploaded2, skipped2 = seed_storage(tmp_path, target, skip_existing=True, workers=2)
    assert skipped2 == 6
    assert uploaded2 == 1
    assert [w[0] for w in target.writes] == ["snapshots/index.json"]


def test_seed_storage_rejects_invalid_index_schema(tmp_path: Path) -> None:
    (tmp_path / "snapshots").mkdir(parents=True)
    (tmp_path / "snapshots" / "index.json").write_text('{"bad": true}', encoding="utf-8")
    target = _RecordingStorage()

    with pytest.raises(Exception):
        seed_storage(tmp_path, target)
    assert target.writes == []
