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


class _FakeBody:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self.closed = False

    def read(self) -> bytes:
        return self._payload

    def close(self) -> None:
        self.closed = True


class _FakeS3Client:
    """In-memory S3-compatible client raising real botocore ClientError."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict[str, object]] = {}
        self.put_calls: list[dict[str, object]] = []
        self.raise_access_denied = False

    def _client_error(self, code: str, status: int, op_name: str) -> Exception:
        from botocore.exceptions import ClientError

        return ClientError(
            {
                "Error": {"Code": code, "Message": code},
                "ResponseMetadata": {"HTTPStatusCode": status},
            },
            op_name,
        )

    def put_object(self, **kwargs: object) -> dict[str, object]:
        if self.raise_access_denied:
            raise self._client_error("AccessDenied", 403, "PutObject")
        bucket = str(kwargs["Bucket"])
        key = str(kwargs["Key"])
        self.objects[(bucket, key)] = dict(kwargs)
        self.put_calls.append(dict(kwargs))
        return {"ETag": '"mock-etag"'}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        if self.raise_access_denied:
            raise self._client_error("AccessDenied", 403, "GetObject")
        entry = self.objects.get((Bucket, Key))
        if entry is None:
            raise self._client_error("NoSuchKey", 404, "GetObject")
        return {"Body": _FakeBody(bytes(entry["Body"]))}  # type: ignore[arg-type]

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        if self.raise_access_denied:
            raise self._client_error("AccessDenied", 403, "HeadObject")
        if (Bucket, Key) not in self.objects:
            raise self._client_error("404", 404, "HeadObject")
        return {"ContentLength": len(bytes(self.objects[(Bucket, Key)]["Body"]))}  # type: ignore[arg-type]


def test_r2_storage_roundtrip_headers_and_404_semantics() -> None:
    from botocore.exceptions import ClientError

    from pipeline.storage import R2Storage

    fake_s3 = _FakeS3Client()
    storage = R2Storage(bucket="mlb-prediction-data", client=fake_s3)

    standings_key = snapshot_standings_key("2027-06-15")
    index_key = snapshot_index_key()

    assert not storage.exists(standings_key)
    with pytest.raises(FileNotFoundError):
        storage.read_bytes(standings_key)

    storage.write_bytes(
        standings_key,
        b'{"as_of_date":"2027-06-15"}',
        content_type="application/json",
        cache_control=CACHE_CONTROL_SNAPSHOT,
    )
    storage.write_bytes(
        index_key,
        b'{"latest_date":"2027-06-15"}',
        content_type="application/json",
        cache_control=CACHE_CONTROL_INDEX,
    )

    assert storage.exists(standings_key)
    assert storage.read_bytes(standings_key) == b'{"as_of_date":"2027-06-15"}'
    assert storage.read_bytes(index_key) == b'{"latest_date":"2027-06-15"}'

    assert len(fake_s3.put_calls) == 2
    assert fake_s3.put_calls[0]["ContentType"] == "application/json"
    assert fake_s3.put_calls[0]["CacheControl"] == CACHE_CONTROL_SNAPSHOT
    assert fake_s3.put_calls[1]["CacheControl"] == CACHE_CONTROL_INDEX

    # Non-404 errors (like 403 AccessDenied) must propagate rather than return False/FileNotFoundError.
    fake_s3.raise_access_denied = True
    with pytest.raises(ClientError):
        storage.exists(standings_key)
    with pytest.raises(ClientError):
        storage.read_bytes(standings_key)


def test_r2_storage_from_env_and_validation() -> None:
    from pipeline.storage import R2Storage

    with pytest.raises(ValueError, match="R2_BUCKET"):
        R2Storage.from_env({})

    with pytest.raises(ValueError, match="R2_ACCOUNT_ID"):
        R2Storage.from_env(
            {
                "R2_BUCKET": "mlb-prediction-data",
                "R2_ACCESS_KEY_ID": "ak",
                "R2_SECRET_ACCESS_KEY": "sk",
            }
        )

    storage = R2Storage.from_env(
        {
            "R2_BUCKET": "mlb-prediction-data",
            "R2_ACCOUNT_ID": "abc123account",
            "R2_ACCESS_KEY_ID": "ak-test",
            "R2_SECRET_ACCESS_KEY": "sk-test",
        }
    )
    assert storage.bucket == "mlb-prediction-data"
    assert storage.endpoint_url == "https://abc123account.r2.cloudflarestorage.com"

    # Explicit endpoint override works too.
    storage_custom = R2Storage.from_env(
        {
            "R2_BUCKET": "mlb-prediction-data",
            "R2_ENDPOINT_URL": "https://custom.r2.endpoint.example/",
            "R2_ACCESS_KEY_ID": "ak-test",
            "R2_SECRET_ACCESS_KEY": "sk-test",
        }
    )
    assert storage_custom.endpoint_url == "https://custom.r2.endpoint.example"

