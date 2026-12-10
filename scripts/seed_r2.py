#!/usr/bin/env python3
"""Upload verified local Parquet archives and JSON snapshots to Cloudflare R2.

Uploads `archive/*.parquet` and `snapshots/{YYYY-MM-DD}/{standings,games}.json`
first (in parallel), and writes `snapshots/index.json` strictly LAST so live
clients never observe a half-seeded bucket.

Usage:
    export R2_ACCOUNT_ID=...
    export R2_BUCKET=mlb-prediction-data
    export R2_ACCESS_KEY_ID=...
    export R2_SECRET_ACCESS_KEY=...
    python3 scripts/seed_r2.py --source-dir data
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from pipeline.export.validators import validate_json_schema
from pipeline.storage import (
    CACHE_CONTROL_INDEX,
    CACHE_CONTROL_SNAPSHOT,
    R2Storage,
    Storage,
    snapshot_index_key,
)


@dataclass(frozen=True)
class UploadItem:
    key: str
    path: Path
    content_type: str
    cache_control: str | None


def collect_seed_items(source_dir: Path) -> tuple[list[UploadItem], UploadItem | None]:
    """Scan local bucket directory for archives, dated snapshots, and index.json.

    Returns ``(pre_index_items, index_item)`` so callers always upload
    ``pre_index_items`` before ``index_item``.
    """
    root = source_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Source data directory does not exist: {root}")

    pre_index: list[UploadItem] = []

    archive_dir = root / "archive"
    if archive_dir.is_dir():
        for pattern in ("games_*.parquet", "boxscores_*.parquet"):
            for path in sorted(archive_dir.glob(pattern)):
                if path.is_file():
                    pre_index.append(
                        UploadItem(
                            key=f"archive/{path.name}",
                            path=path,
                            content_type="application/octet-stream",
                            cache_control=None,
                        )
                    )

    snapshots_dir = root / "snapshots"
    index_item: UploadItem | None = None
    if snapshots_dir.is_dir():
        index_path = snapshots_dir / "index.json"
        if index_path.is_file():
            raw_index = json.loads(index_path.read_text(encoding="utf-8"))
            validate_json_schema(raw_index, "SnapshotIndex")
            index_item = UploadItem(
                key=snapshot_index_key(),
                path=index_path,
                content_type="application/json",
                cache_control=CACHE_CONTROL_INDEX,
            )

        for date_dir in sorted(p for p in snapshots_dir.iterdir() if p.is_dir()):
            for filename in ("standings.json", "games.json"):
                snap_path = date_dir / filename
                if snap_path.is_file():
                    pre_index.append(
                        UploadItem(
                            key=f"snapshots/{date_dir.name}/{filename}",
                            path=snap_path,
                            content_type="application/json",
                            cache_control=CACHE_CONTROL_SNAPSHOT,
                        )
                    )

    return pre_index, index_item


def _upload_one(
    storage: Storage,
    item: UploadItem,
    *,
    skip_existing: bool,
    dry_run: bool,
) -> tuple[str, bool]:
    if skip_existing and storage.exists(item.key):
        return (item.key, False)
    if not dry_run:
        storage.write_bytes(
            item.key,
            item.path.read_bytes(),
            content_type=item.content_type,
            cache_control=item.cache_control,
        )
    return (item.key, True)


def seed_storage(
    source_dir: Path,
    storage: Storage,
    *,
    skip_existing: bool = False,
    dry_run: bool = False,
    workers: int = 8,
) -> tuple[int, int]:
    """Upload local archives and snapshots to ``storage`` with index.json last.

    Returns ``(uploaded_count, skipped_count)``.
    """
    pre_index, index_item = collect_seed_items(source_dir)
    if not pre_index and index_item is None:
        raise ValueError(f"No archive/*.parquet or snapshots/* files found in {source_dir}")

    uploaded = 0
    skipped = 0

    max_workers = max(1, workers)
    if max_workers == 1 or len(pre_index) <= 1:
        for item in pre_index:
            _, did_upload = _upload_one(
                storage,
                item,
                skip_existing=skip_existing,
                dry_run=dry_run,
            )
            if did_upload:
                uploaded += 1
            else:
                skipped += 1
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(
                    _upload_one,
                    storage,
                    item,
                    skip_existing=skip_existing,
                    dry_run=dry_run,
                )
                for item in pre_index
            ]
            for fut in as_completed(futures):
                _, did_upload = fut.result()
                if did_upload:
                    uploaded += 1
                else:
                    skipped += 1

    # Always write snapshots/index.json strictly LAST (never skipped so pointer is fresh).
    if index_item is not None:
        _, did_upload = _upload_one(
            storage,
            index_item,
            skip_existing=False,
            dry_run=dry_run,
        )
        if did_upload:
            uploaded += 1

    return uploaded, skipped


def main(argv: list[str] | None = None, *, storage: Storage | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Seed Cloudflare R2 bucket from a local data/ directory (index.json uploaded last)."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data"),
        help="Local bucket root containing archive/ and snapshots/ (default: ./data).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip archives and dated snapshots already present in R2 (index.json is still updated last).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report objects that would be uploaded without writing to R2.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel upload workers for archives and dated snapshots (default: 8).",
    )
    args = parser.parse_args(argv)

    target_storage = storage if storage is not None else R2Storage.from_env()
    uploaded, skipped = seed_storage(
        args.source_dir,
        target_storage,
        skip_existing=args.skip_existing,
        dry_run=args.dry_run,
        workers=args.workers,
    )
    mode = "DRY RUN" if args.dry_run else "UPLOADED"
    print(f"[{mode}] Seed complete: {uploaded} uploaded, {skipped} skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
