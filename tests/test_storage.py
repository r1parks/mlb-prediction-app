"""Unit tests for pipeline.storage (Storage ABC and LocalStorage)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.storage import (
    CACHE_CONTROL_INDEX,
    CACHE_CONTROL_SNAPSHOT,
    LocalStorage,
    Storage,
    archive_games_key,
    normalize_storage_key,
    snapshot_games_key,
    snapshot_index_key,
    snapshot_standings_key,
)


def test_storage_abc_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        Storage()  # type: ignore[abstract]


def test_bucket_layout_key_helpers() -> None:
    assert archive_games_key(2025) == "archive/games_2025.parquet"
    assert snapshot_index_key() == "snapshots/index.json"
    assert snapshot_standings_key("2027-06-15") == "snapshots/2027-06-15/standings.json"
    assert snapshot_games_key("2027-06-15") == "snapshots/2027-06-15/games.json"


def test_local_storage_roundtrip_bucket_layout(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)

    archive_key = archive_games_key(2025)
    standings_key = snapshot_standings_key("2027-06-15")
    games_key = snapshot_games_key("2027-06-15")
    index_key = snapshot_index_key()

    assert not storage.exists(archive_key)
    assert not storage.exists(standings_key)
    assert not storage.exists(games_key)
    assert not storage.exists(index_key)

    parquet_bytes = b"PAR1\x00\x01\x02mock-parquet-payloadPAR1"
    standings_bytes = b'{"as_of_date": "2027-06-15"}'
    games_bytes = b'{"games": []}'
    index_bytes = b'{"latest_date": "2027-06-15"}'

    storage.write_bytes(archive_key, parquet_bytes, content_type="application/octet-stream")
    storage.write_bytes(
        standings_key,
        standings_bytes,
        content_type="application/json",
        cache_control=CACHE_CONTROL_SNAPSHOT,
    )
    storage.write_bytes(
        games_key,
        games_bytes,
        content_type="application/json",
        cache_control=CACHE_CONTROL_SNAPSHOT,
    )
    storage.write_bytes(
        index_key,
        index_bytes,
        content_type="application/json",
        cache_control=CACHE_CONTROL_INDEX,
    )

    assert storage.exists(archive_key)
    assert storage.exists(standings_key)
    assert storage.exists(games_key)
    assert storage.exists(index_key)

    assert storage.read_bytes(archive_key) == parquet_bytes
    assert storage.read_bytes(standings_key) == standings_bytes
    assert storage.read_bytes(games_key) == games_bytes
    assert storage.read_bytes(index_key) == index_bytes

    # Verify exact on-disk layout mirrors production R2 bucket layout.
    assert (tmp_path / "archive" / "games_2025.parquet").is_file()
    assert (tmp_path / "snapshots" / "index.json").is_file()
    assert (tmp_path / "snapshots" / "2027-06-15" / "standings.json").is_file()
    assert (tmp_path / "snapshots" / "2027-06-15" / "games.json").is_file()


def test_local_storage_overwrite_is_atomic_and_leaves_no_temp_files(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    key = snapshot_index_key()

    storage.write_bytes(key, b'{"latest_revision": "20270615T090000Z"}')
    storage.write_bytes(key, b'{"latest_revision": "20270615T150000Z"}')

    assert storage.read_bytes(key) == b'{"latest_revision": "20270615T150000Z"}'
    entries = list((tmp_path / "snapshots").iterdir())
    assert [p.name for p in entries] == ["index.json"]
    assert (entries[0].stat().st_mode & 0o777) == 0o644


def test_local_storage_missing_and_directory_reads_raise_file_not_found(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    storage.write_bytes(snapshot_standings_key("2027-06-15"), b"{}")

    with pytest.raises(FileNotFoundError):
        storage.read_bytes("snapshots/2027-06-16/standings.json")

    assert not storage.exists("snapshots/2027-06-15")
    with pytest.raises(FileNotFoundError):
        storage.read_bytes("snapshots/2027-06-15")


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "/snapshots/index.json",
        "snapshots/index.json/",
        "../outside.json",
        "snapshots/../index.json",
        "./snapshots/index.json",
        "snapshots//index.json",
        "snapshots\\index.json",
        "snapshots/index\x00.json",
    ],
)
def test_local_storage_rejects_invalid_keys(tmp_path: Path, bad_key: str) -> None:
    storage = LocalStorage(tmp_path)

    with pytest.raises(ValueError):
        normalize_storage_key(bad_key)
    with pytest.raises(ValueError):
        storage.exists(bad_key)
    with pytest.raises(ValueError):
        storage.read_bytes(bad_key)
    with pytest.raises(ValueError):
        storage.write_bytes(bad_key, b"data")
