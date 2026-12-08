"""Pluggable byte-level storage interface with LocalStorage and R2Storage backends.

All pipeline reads and writes (Parquet season archives and JSON snapshots)
go through this interface using a single canonical bucket layout shared
between LocalStorage (development/tests) and R2Storage (Cloudflare R2):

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


def archive_boxscores_key(season: int) -> str:
    """Return the canonical storage key for a season's boxscore Parquet archive."""
    return f"archive/boxscores_{season}.parquet"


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


def _is_not_found_error(exc: Exception) -> bool:
    """Return True if an S3/R2 ClientError indicates a missing object (HTTP 404)."""
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return False
    code = str(response.get("Error", {}).get("Code", ""))
    status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return code in {"404", "NoSuchKey", "NotFound"} or status == 404


def _build_r2_client(
    *,
    endpoint_url: str,
    access_key_id: str,
    secret_access_key: str,
) -> object:
    """Create a boto3 S3 client configured for Cloudflare R2 compatibility."""
    import boto3
    from botocore.config import Config

    config_kwargs: dict[str, object] = {
        "signature_version": "s3v4",
        "retries": {"max_attempts": 5, "mode": "standard"},
    }
    try:
        client_config = Config(
            **config_kwargs,
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        )
    except TypeError:  # Older botocore without checksum config kwargs
        client_config = Config(**config_kwargs)

    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
        region_name="auto",
        config=client_config,
    )


class R2Storage(Storage):
    """Cloudflare R2 storage backend using the S3-compatible API.

    Honors the exact same bucket key layout as LocalStorage (`archive/` and
    `snapshots/`), setting `Content-Type` and `Cache-Control` object headers
    on writes so Cloudflare's CDN serves `snapshots/index.json` and dated
    snapshots with the configured caching policy.
    """

    def __init__(
        self,
        *,
        bucket: str,
        endpoint_url: str | None = None,
        account_id: str | None = None,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
        client: object | None = None,
    ) -> None:
        if not bucket or not bucket.strip():
            raise ValueError("R2Storage requires a non-empty bucket name.")
        self.bucket = bucket.strip()

        resolved_endpoint = endpoint_url.strip().rstrip("/") if endpoint_url else None
        if resolved_endpoint is None and account_id and account_id.strip():
            resolved_endpoint = f"https://{account_id.strip()}.r2.cloudflarestorage.com"
        self.endpoint_url = resolved_endpoint

        if client is not None:
            self._client = client
        else:
            if not resolved_endpoint:
                raise ValueError(
                    "R2Storage requires either endpoint_url or account_id when client is not provided."
                )
            if not access_key_id or not access_key_id.strip():
                raise ValueError("R2Storage requires a non-empty access_key_id.")
            if not secret_access_key or not secret_access_key.strip():
                raise ValueError("R2Storage requires a non-empty secret_access_key.")
            self._client = _build_r2_client(
                endpoint_url=resolved_endpoint,
                access_key_id=access_key_id.strip(),
                secret_access_key=secret_access_key.strip(),
            )

    @classmethod
    def from_env(cls, env: dict[str, str] | os._Environ[str] | None = None) -> R2Storage:
        """Construct R2Storage from environment variables.

        Required variables:
          - R2_BUCKET
          - R2_ACCESS_KEY_ID
          - R2_SECRET_ACCESS_KEY
          - R2_ENDPOINT_URL or R2_ACCOUNT_ID
        """
        source = os.environ if env is None else env
        bucket = source.get("R2_BUCKET", "").strip()
        endpoint_url = source.get("R2_ENDPOINT_URL", "").strip() or None
        account_id = source.get("R2_ACCOUNT_ID", "").strip() or None
        access_key_id = source.get("R2_ACCESS_KEY_ID", "").strip()
        secret_access_key = source.get("R2_SECRET_ACCESS_KEY", "").strip()

        missing: list[str] = []
        if not bucket:
            missing.append("R2_BUCKET")
        if not endpoint_url and not account_id:
            missing.append("R2_ACCOUNT_ID (or R2_ENDPOINT_URL)")
        if not access_key_id:
            missing.append("R2_ACCESS_KEY_ID")
        if not secret_access_key:
            missing.append("R2_SECRET_ACCESS_KEY")
        if missing:
            raise ValueError(
                f"Missing required Cloudflare R2 environment variable(s): {', '.join(missing)}"
            )

        return cls(
            bucket=bucket,
            endpoint_url=endpoint_url,
            account_id=account_id,
            access_key_id=access_key_id,
            secret_access_key=secret_access_key,
        )

    def read_bytes(self, key: str) -> bytes:
        normalized = normalize_storage_key(key)
        try:
            response = self._client.get_object(Bucket=self.bucket, Key=normalized)  # type: ignore[attr-defined]
        except Exception as exc:
            if _is_not_found_error(exc):
                raise FileNotFoundError(
                    f"Object not found in R2Storage ({self.bucket}): {normalized}"
                ) from exc
            raise

        body = response["Body"]
        try:
            data = body.read()
        finally:
            close_fn = getattr(body, "close", None)
            if callable(close_fn):
                close_fn()
        return bytes(data)

    def write_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str | None = None,
        cache_control: str | None = None,
    ) -> None:
        normalized = normalize_storage_key(key)
        params: dict[str, object] = {
            "Bucket": self.bucket,
            "Key": normalized,
            "Body": data,
        }
        if content_type:
            params["ContentType"] = content_type
        if cache_control:
            params["CacheControl"] = cache_control
        self._client.put_object(**params)  # type: ignore[attr-defined]

    def exists(self, key: str) -> bool:
        normalized = normalize_storage_key(key)
        try:
            self._client.head_object(Bucket=self.bucket, Key=normalized)  # type: ignore[attr-defined]
        except Exception as exc:
            if _is_not_found_error(exc):
                return False
            raise
        return True

