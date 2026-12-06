"""Pipeline CLI entrypoint.

Step 2 supports archiving completed seasons to Parquet via Storage:
    python -m pipeline.run_daily --archive-season 2021
    python -m pipeline.run_daily --archive-season 2021 2022 2023 2024 2025 2026

Step 6 will add daily snapshot publishing (--as-of) and full-season backfills (--backfill).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from pipeline.ingest.base import MLBDataProvider
from pipeline.ingest.mlb_api import MLBStatsAPIClient
from pipeline.ingest.normalize import archive_season
from pipeline.storage import LocalStorage, Storage, archive_games_key

DEFAULT_STORAGE_DIR = Path("data")


def _build_storage(storage_dir: Path) -> Storage:
    return LocalStorage(storage_dir)


def main(
    argv: list[str] | None = None,
    *,
    provider: MLBDataProvider | None = None,
    storage: Storage | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="MLB Prediction Web App pipeline CLI.")
    parser.add_argument(
        "--archive-season",
        type=int,
        nargs="+",
        metavar="YYYY",
        help="Archive one or more MLB seasons (R + F,D,L,W) into archive/games_{YYYY}.parquet.",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=Path(os.environ.get("MLB_STORAGE_DIR", str(DEFAULT_STORAGE_DIR))),
        help="Root directory for LocalStorage (default: ./data or $MLB_STORAGE_DIR).",
    )
    args = parser.parse_args(argv)

    if not args.archive_season:
        parser.error("Specify --archive-season YYYY (additional modes will be added in Step 6).")

    active_storage = storage if storage is not None else _build_storage(args.storage_dir)
    provider_cm = nullcontext(provider) if provider is not None else MLBStatsAPIClient()

    with provider_cm as active_provider:
        for season in args.archive_season:
            games = archive_season(season, active_provider, active_storage)
            counts_by_type = Counter(g.game_type for g in games)
            counts_by_status = Counter(g.status for g in games)
            key = archive_games_key(season)
            print(
                f"Archived {season} -> {args.storage_dir / key}: "
                f"{len(games)} games (types={dict(sorted(counts_by_type.items()))}, "
                f"statuses={dict(sorted(counts_by_status.items()))})"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
