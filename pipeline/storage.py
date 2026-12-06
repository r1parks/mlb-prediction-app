"""Pluggable byte-level storage interface and LocalStorage implementation.

All pipeline reads and writes (Parquet season archives and JSON snapshots)
go through this interface using a single canonical bucket layout shared
between LocalStorage (development/tests) and R2Storage (production, Step 8):

    bucket/
    ├── archive/
    │   └── games_{year}.parquet
    └── snapshots/
        ├── index.json
        └── {YYYY-MM-DD}/
            ├── standings.json
            └── games.json
"""

from __future__ import annotations

import os
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path, PurePosixPath

CACHE_CONTROL_INDEX = "public, max-age=300"
CACHE_CONTROL_SNAPSHOT = "public, max-age=3600"


def archive_games_key(season: int) -> str:
    """Return the canonical storage key for a season's Parquet archive."""
    return f"archive/games_{season}.parquet"


def snapshot_index_key() -> str:
    """Return the canonical storage key for the snapshot index."""
    return "snapshots/index.json"


def snapshot_standings_key(as_of_date: str) -> str:
    """Return the canonical storage key for a date's standings snapshot."""
    return f"snapshots/{as_of_date}/standings.json"


def snapshot_games_key(as_of_date: str) -> str:
    """Return the canonical storage key for a date's games snapshot."""
    return f"snapshots/{as_of_date}/games.json"


def normalize_storage_key(key: str) -> str:
    """Validate and normalize a relative POSIX object key.

    Rejects empty keys, absolute paths, backslashes, NUL bytes, and
    directory traversal segments ('.', '..').
    """
    if not isinstance(key, str) or not key:
        raise ValueError("Storage key must be a non-empty string.")
    if "\x00" in key:
        raise ValueError(f"Storage key contains NUL byte: {key!r}")
    if "\\" in key:
        raise ValueError(f"Storage key must use forward slashes: {key!r}")
    if key.startswith("/") or key.endswith("/"):
        raise ValueError(f"Storage key must be relative without leading/trailing slash: {key!r}")

    parts = key.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Storage key contains invalid path segment: {key!r}")

    return str(PurePosixPath(*parts))


class Storage(ABC):
    """Minimal byte-level storage contract shared by local and cloud backends."""

    @abstractmethod
    def read_bytes(self, key: str) -> bytes:
        """Read and return raw bytes for ``key``.

        Raises:
            FileNotFoundError: If ``key`` does not exist.
            ValueError: If ``key`` is invalid.
        """

    @abstractmethod
    def write_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str | None = None,
        cache_control: str | None = None,
    ) -> None:
        """Write raw ``data`` bytes to ``key``.

        Optional ``content_type`` and ``cache_control`` metadata are accepted so
        callers remain storage-agnostic when switching to cloud backends (e.g., R2).
        """

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Return True if an object exists at ``key``, False otherwise."""


class LocalStorage(Storage):
    """Filesystem-backed Storage mirroring the exact production R2 bucket layout."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def _resolve_key(self, key: str) -> Path:
        normalized = normalize_storage_key(key)
        target = (self.root / normalized).resolve()
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"Storage key escapes root directory: {key!r}") from exc
        return target

    def read_bytes(self, key: str) -> bytes:
        path = self._resolve_key(key)
        if not path.is_file():
            raise FileNotFoundError(f"Object not found in LocalStorage: {key}")
        return path.read_bytes()

    def write_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str | None = None,
        cache_control: str | None = None,
    ) -> None:
        del content_type, cache_control  # Unused on local filesystem; honored by R2Storage.
        path = self._resolve_key(key)
        path.parent.mkdir(parents=True, exist_ok=True)

        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp_path, 0o644)
            os.replace(tmp_path, path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def exists(self, key: str) -> bool:
        path = self._resolve_key(key)
        return path.is_file()
