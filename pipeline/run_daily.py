"""End-to-end MLB Prediction Web App pipeline CLI.

Modes:
  1. Single-date publish (default; defaults to today in US/Eastern):
       python -m pipeline.run_daily --as-of 2026-06-15
  2. Full-season local backfill (reads Parquet archives once into memory):
       python -m pipeline.run_daily --backfill --season 2026
  3. Archive completed season(s) into archive/games_{YYYY}.parquet:
       python -m pipeline.run_daily --archive-season 2021 2022 2023 2024 2025 2026
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from pipeline.export.writer import (
    SnapshotOrigin,
    build_games_payload,
    build_standings_payload,
    existing_snapshot_origin,
    publish_snapshot,
    should_skip_offseason_publish,
    utc_now_iso,
)
from pipeline.games import EASTERN_TZ
from pipeline.ingest.base import MLBDataProvider
from pipeline.ingest.boxscores import (
    GameBoxscore,
    load_archived_boxscores,
    sync_season_boxscores,
)
from pipeline.ingest.mlb_api import MLBStatsAPIClient
from pipeline.ingest.normalize import (
    Game,
    Team,
    archive_season,
    games_to_parquet_bytes,
    load_archived_season,
    normalize_schedule,
    normalize_teams,
)
from pipeline.model.base import IncrementalPredictor, Predictor
from pipeline.model.production import get_production_predictor
from pipeline.model.registry import get_predictor_factory, list_registered_models
from pipeline.model.strength import compute_strength_ratings
from pipeline.sim.regular_season import DEFAULT_N_SIMS, simulate_season
from pipeline.state import (
    GamePartition,
    SeasonPhase,
    derive_standings,
    determine_season_phase,
    get_opening_day,
    get_upcoming_window_games,
    is_season_archive_complete,
    is_world_series_decided,
    partition_games_as_of,
    select_active_season,
)
from pipeline.storage import (
    LocalStorage,
    R2Storage,
    Storage,
    archive_boxscores_key,
    archive_games_key,
)
from pipeline.team_stats import derive_team_stats

logger = logging.getLogger(__name__)

DEFAULT_STORAGE_DIR = Path("data")
BURN_IN_YEARS = 5


@dataclass(frozen=True)
class DailyRunResult:
    """Outcome summary for a single-date pipeline run."""

    as_of_date: str
    season: int
    season_phase: SeasonPhase
    published: bool
    skipped_reason: str | None = None
    latest_revision: str | None = None
    upcoming_games_count: int = 0


def _today_eastern_iso() -> str:
    return datetime.now(EASTERN_TZ).date().isoformat()


def _load_burn_in_games(
    target_season: int,
    storage: Storage,
    *,
    burn_in_years: int = BURN_IN_YEARS,
) -> list[Game]:
    expected_years = list(range(target_season - burn_in_years, target_season))
    games: list[Game] = []
    loaded_years: list[int] = []
    missing_years: list[int] = []
    incomplete_years: list[int] = []

    for year in expected_years:
        if not storage.exists(archive_games_key(year)):
            missing_years.append(year)
            continue
        season_games = load_archived_season(year, storage)
        if not is_season_archive_complete(season_games):
            incomplete_years.append(year)
        games.extend(season_games)
        loaded_years.append(year)

    logger.info("Loaded burn-in archives for season %d: %s", target_season, loaded_years)
    if missing_years:
        logger.warning(
            "Burn-in degraded for season %d: missing %d/%d archived season(s) %s (loaded %s).",
            target_season,
            len(missing_years),
            burn_in_years,
            missing_years,
            loaded_years,
        )
    if incomplete_years:
        logger.warning(
            "Burn-in archive(s) %s appear incomplete (unfinished regular season or undecided WS).",
            incomplete_years,
        )
    return games


def _load_burn_in_boxscores(
    target_season: int,
    storage: Storage,
    *,
    burn_in_years: int = BURN_IN_YEARS,
) -> dict[int, GameBoxscore]:
    expected_years = list(range(target_season - burn_in_years, target_season))
    boxscores: dict[int, GameBoxscore] = {}
    loaded_years: list[int] = []
    missing_years: list[int] = []

    for year in expected_years:
        if not storage.exists(archive_boxscores_key(year)):
            missing_years.append(year)
            continue
        boxscores.update(load_archived_boxscores(year, storage))
        loaded_years.append(year)

    logger.info(
        "Loaded burn-in boxscores for season %d: %s (%d games)",
        target_season,
        loaded_years,
        len(boxscores),
    )
    if missing_years:
        logger.warning(
            "Burn-in boxscores missing for %d/%d season(s) %s (loaded %s).",
            len(missing_years),
            burn_in_years,
            missing_years,
            loaded_years,
        )
    return boxscores


def _fetch_normalized_season(
    season: int,
    provider: MLBDataProvider,
) -> tuple[list[Team], list[Game]]:
    teams = normalize_teams(provider.fetch_teams(season), season=season)
    valid_ids = {t.team_id for t in teams}
    games = normalize_schedule(
        provider.fetch_schedule(season),
        season=season,
        valid_team_ids=valid_ids,
    )
    return teams, games


def _resolve_active_season_data(
    as_of_date: str,
    provider: MLBDataProvider,
    storage: Storage,
    *,
    explicit_season: int | None = None,
) -> tuple[int, list[Team], list[Game]]:
    """Determine active season via the 14-day preseason rule and load its teams + games."""
    if explicit_season is not None:
        teams, games = _fetch_normalized_season(explicit_season, provider)
        return explicit_season, teams, games

    cal_year = date.fromisoformat(as_of_date).year
    cal_teams, cal_games = _fetch_normalized_season(cal_year, provider)
    cal_opening_day = get_opening_day(cal_games)
    active_season = select_active_season(as_of_date, cal_opening_day)

    if active_season == cal_year:
        return active_season, cal_teams, cal_games

    # Prior season (winter offseason before Y's 14-day preseason window opens).
    prev_teams = normalize_teams(provider.fetch_teams(active_season), season=active_season)
    archive_key = archive_games_key(active_season)
    if storage.exists(archive_key):
        archived_games = load_archived_season(active_season, storage)
        if is_season_archive_complete(archived_games):
            return active_season, prev_teams, archived_games
        logger.warning(
            "Archived season %d at %s is incomplete; fetching finalized schedule from provider.",
            active_season,
            archive_key,
        )

    valid_ids = {t.team_id for t in prev_teams}
    prev_games = normalize_schedule(
        provider.fetch_schedule(active_season),
        season=active_season,
        valid_team_ids=valid_ids,
    )
    return active_season, prev_teams, prev_games


def _ensure_complete_archive(
    season: int,
    season_games: list[Game],
    provider: MLBDataProvider,
    storage: Storage,
) -> None:
    """Write or refresh `archive/{games,boxscores}_{season}.parquet` when missing or incomplete."""
    archive_key = archive_games_key(season)
    needs_games_write = True
    if storage.exists(archive_key):
        existing_games = load_archived_season(season, storage)
        if is_season_archive_complete(existing_games):
            needs_games_write = False
        else:
            logger.warning("Refreshing incomplete archive %s with finalized %d season.", archive_key, season)
    if needs_games_write:
        storage.write_bytes(
            archive_key,
            games_to_parquet_bytes(season_games),
            content_type="application/octet-stream",
        )
    # Also ensure boxscores for all final games are archived (incremental / no-op if complete).
    sync_season_boxscores(season, season_games, provider, storage)


def _compute_and_publish_date(
    *,
    season: int,
    teams: list[Team],
    partition: GamePartition,
    season_phase: SeasonPhase,
    predictor: Predictor,
    storage: Storage,
    snapshot_origin: SnapshotOrigin,
    n_sims: int,
    seed: int,
    generated_at: str | None,
    boxscores: Mapping[int, GameBoxscore] | None = None,
) -> DailyRunResult:
    """Shared simulate -> validate -> publish path used by single-date and backfill runs."""
    teams_by_id = {t.team_id: t for t in teams}
    standings = derive_standings(teams, partition)
    team_stats = derive_team_stats(teams, partition, boxscores=boxscores)
    strength_ratings = compute_strength_ratings(
        sorted(teams_by_id.keys()),
        predictor,
        season=season,
        as_of_date=partition.as_of_date,
    )
    sim_result = simulate_season(
        standings,
        partition,
        predictor,
        season_phase,
        n_sims=n_sims,
        seed=seed,
    )
    upcoming = get_upcoming_window_games(
        partition,
        season_phase,
        valid_team_ids=teams_by_id.keys(),
    )
    home_win_probs = {
        g.game_pk: predictor.predict_game(
            g.home_team_id,  # type: ignore[arg-type]
            g.away_team_id,  # type: ignore[arg-type]
            ctx={
                "season": g.season,
                "date": g.date,
                "game_datetime": g.game_datetime,
                "venue_id": g.venue_id,
                "game_number": g.game_number,
                "home_starter_id": g.home_starter_id,
                "away_starter_id": g.away_starter_id,
            },
        )
        for g in upcoming
    }

    ts = generated_at if generated_at is not None else utc_now_iso()
    standings_payload = build_standings_payload(
        standings,
        sim_result,
        predictor.get_team_metrics(),
        generated_at=ts,
        snapshot_origin=snapshot_origin,
        model_version=predictor.model_version,
        strength_ratings=strength_ratings,
        team_stats=team_stats,
    )
    games_payload = build_games_payload(
        upcoming,
        home_win_probs,
        teams_by_id,
        as_of_date=partition.as_of_date,
        season_phase=season_phase,
        generated_at=ts,
        snapshot_origin=snapshot_origin,
    )
    index_payload = publish_snapshot(
        storage,
        standings_payload,
        games_payload,
        generated_at=ts,
    )

    return DailyRunResult(
        as_of_date=partition.as_of_date,
        season=season,
        season_phase=season_phase,
        published=True,
        latest_revision=index_payload["latest_revision"],
        upcoming_games_count=len(upcoming),
    )


def run_single_date(
    *,
    as_of_date: str,
    provider: MLBDataProvider,
    storage: Storage,
    predictor_factory: Callable[[], Predictor] = get_production_predictor,
    snapshot_origin: SnapshotOrigin = "live",
    n_sims: int = DEFAULT_N_SIMS,
    seed: int = 42,
    explicit_season: int | None = None,
    generated_at: str | None = None,
    force: bool = False,
) -> DailyRunResult:
    """Execute the full ingest -> state -> model -> simulate -> validate -> publish pipeline."""
    active_season, teams, season_games = _resolve_active_season_data(
        as_of_date,
        provider,
        storage,
        explicit_season=explicit_season,
    )
    teams_by_id = {t.team_id: t for t in teams}
    partition = partition_games_as_of(season_games, as_of_date)
    season_phase = determine_season_phase(partition)
    predictor = predictor_factory()

    # Auto-archive ONLY once the World Series has actually been decided (never in pre-season offseason).
    if season_phase == "offseason" and is_world_series_decided(partition.completed_postseason):
        _ensure_complete_archive(active_season, season_games, provider, storage)
        if not force:
            skip, existing_date = should_skip_offseason_publish(
                storage,
                active_season=active_season,
                as_of_date=as_of_date,
                model_version=predictor.model_version,
            )
            if skip:
                return DailyRunResult(
                    as_of_date=as_of_date,
                    season=active_season,
                    season_phase=season_phase,
                    published=False,
                    skipped_reason=(
                        f"Final offseason snapshot for season {active_season} already published "
                        f"on {existing_date}"
                    ),
                )

    burn_in_games = _load_burn_in_games(active_season, storage)
    season_boxscores, newly_fetched = sync_season_boxscores(
        active_season,
        partition.completed_regular,
        provider,
        storage,
        max_workers=12,
    )
    if newly_fetched > 0:
        logger.info(
            "Synced %d new boxscore(s) for season %d (%d total archived).",
            newly_fetched,
            active_season,
            len(season_boxscores),
        )
    if hasattr(predictor, "set_boxscores"):
        all_boxscores = _load_burn_in_boxscores(active_season, storage)
        all_boxscores.update(season_boxscores)
        predictor.set_boxscores(all_boxscores)  # type: ignore[attr-defined]

    predictor.fit(
        burn_in_games + list(partition.completed_regular),
        prior={
            "target_season": active_season,
            "as_of_date": as_of_date,
            "team_ids": list(teams_by_id.keys()),
        },
    )

    return _compute_and_publish_date(
        season=active_season,
        teams=teams,
        partition=partition,
        season_phase=season_phase,
        predictor=predictor,
        storage=storage,
        snapshot_origin=snapshot_origin,
        n_sims=n_sims,
        seed=seed,
        generated_at=generated_at,
        boxscores=season_boxscores,
    )


def _default_backfill_date_range(season_games: list[Game]) -> tuple[date, date]:
    opening = date.fromisoformat(get_opening_day(season_games))
    final_dates = [
        g.completion_date
        for g in season_games
        if g.status == "final" and g.completion_date is not None
    ]
    if not final_dates:
        return opening, opening
    last_day = date.fromisoformat(max(final_dates)) + timedelta(days=1)
    return opening, last_day


def run_backfill_season(
    *,
    season: int,
    provider: MLBDataProvider,
    storage: Storage,
    predictor_factory: Callable[[], Predictor] = get_production_predictor,
    start_date: str | None = None,
    end_date: str | None = None,
    n_sims: int = DEFAULT_N_SIMS,
    seed: int = 42,
    generated_at: str | None = None,
    force: bool = False,
    overwrite_live: bool = False,
    progress_fn: Callable[[int, int, str, SeasonPhase], None] | None = None,
) -> list[DailyRunResult]:
    """Backfill an archived season day by day, reading Parquet archives once into memory.

    Preserves any existing `snapshot_origin == "live"` snapshots unless
    `overwrite_live=True` (or `force=True`).
    """
    if not storage.exists(archive_games_key(season)):
        raise FileNotFoundError(
            f"Missing {archive_games_key(season)} in storage. "
            f"Run `python -m pipeline.run_daily --archive-season {season}` first."
        )

    season_games = load_archived_season(season, storage)
    burn_in_games = _load_burn_in_games(season, storage)
    teams = normalize_teams(provider.fetch_teams(season), season=season)
    team_id_list = [t.team_id for t in teams]

    default_start, default_end = _default_backfill_date_range(season_games)
    d_start = date.fromisoformat(start_date) if start_date else default_start
    d_end = date.fromisoformat(end_date) if end_date else default_end
    if d_end < d_start:
        raise ValueError(f"end_date ({d_end}) cannot precede start_date ({d_start})")

    all_dates: list[str] = []
    cur = d_start
    while cur <= d_end:
        all_dates.append(cur.isoformat())
        cur += timedelta(days=1)

    predictor = predictor_factory()
    season_boxscores: dict[int, GameBoxscore] = {}
    if storage.exists(archive_boxscores_key(season)):
        season_boxscores = load_archived_boxscores(season, storage)
        final_reg_pks = {g.game_pk for g in season_games if g.game_type == "R" and g.status == "final"}
        covered = len(final_reg_pks.intersection(season_boxscores.keys()))
        if final_reg_pks and covered < len(final_reg_pks):
            logger.warning(
                "Partial boxscore archive for season %d: %d/%d (%.1f%%) final regular-season games covered.",
                season,
                covered,
                len(final_reg_pks),
                (covered / len(final_reg_pks)) * 100.0,
            )
    else:
        logger.warning(
            "Missing %s in storage during backfill; boxscore-based models and stats will degrade.",
            archive_boxscores_key(season),
        )
    if hasattr(predictor, "set_boxscores"):
        all_boxscores = _load_burn_in_boxscores(season, storage)
        all_boxscores.update(season_boxscores)
        predictor.set_boxscores(all_boxscores)  # type: ignore[attr-defined]

    is_incremental = isinstance(predictor, IncrementalPredictor)
    if is_incremental:
        predictor.fit(
            burn_in_games,
            prior={"target_season": season, "team_ids": team_id_list},
        )

    allow_overwrite_live = overwrite_live or force
    results: list[DailyRunResult] = []
    total_days = len(all_dates)

    for idx, as_of_str in enumerate(all_dates, start=1):
        partition = partition_games_as_of(season_games, as_of_str)
        season_phase = determine_season_phase(partition)

        # Always keep incremental predictor up to date even if this date's publish is skipped.
        if is_incremental:
            assert isinstance(predictor, IncrementalPredictor)
            predictor.partial_fit(
                partition.completed_regular,
                target_season=season,
                as_of_date=as_of_str,
            )

        if not allow_overwrite_live and existing_snapshot_origin(storage, as_of_str) == "live":
            logger.info("Preserving existing live snapshot on %s during backfill.", as_of_str)
            results.append(
                DailyRunResult(
                    as_of_date=as_of_str,
                    season=season,
                    season_phase=season_phase,
                    published=False,
                    skipped_reason="Preserved existing live snapshot (pass --overwrite-live to overwrite)",
                )
            )
            if progress_fn is not None:
                progress_fn(idx, total_days, as_of_str, season_phase)
            continue

        if not is_incremental:
            predictor.fit(
                burn_in_games + list(partition.completed_regular),
                prior={
                    "target_season": season,
                    "as_of_date": as_of_str,
                    "team_ids": team_id_list,
                },
            )

        res = _compute_and_publish_date(
            season=season,
            teams=teams,
            partition=partition,
            season_phase=season_phase,
            predictor=predictor,
            storage=storage,
            snapshot_origin="backfill",
            n_sims=n_sims,
            seed=seed,
            generated_at=generated_at,
            boxscores=season_boxscores,
        )
        results.append(res)
        if progress_fn is not None:
            progress_fn(idx, total_days, as_of_str, season_phase)

    return results


def _build_storage(storage_backend: str, storage_dir: Path) -> Storage:
    if storage_backend == "r2":
        return R2Storage.from_env()
    if storage_backend == "local":
        return LocalStorage(storage_dir)
    raise ValueError(f"Unsupported storage backend: {storage_backend!r}")


def main(
    argv: list[str] | None = None,
    *,
    provider: MLBDataProvider | None = None,
    storage: Storage | None = None,
    predictor_factory: Callable[[], Predictor] = get_production_predictor,
) -> int:
    parser = argparse.ArgumentParser(description="MLB Prediction Web App pipeline CLI.")
    parser.add_argument(
        "--archive-season",
        type=int,
        nargs="+",
        metavar="YYYY",
        help="Archive one or more completed MLB seasons (games + boxscores Parquet).",
    )
    parser.add_argument(
        "--as-of",
        type=str,
        default=None,
        metavar="YYYY-MM-DD",
        help="Run single-date publish for YYYY-MM-DD (defaults to today in US/Eastern).",
    )
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="Backfill snapshots for --season YYYY from Parquet archives.",
    )
    parser.add_argument(
        "--season",
        type=int,
        default=None,
        metavar="YYYY",
        help="Season year (required for --backfill; optional override for --as-of).",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        metavar="YYYY-MM-DD",
        help="Optional backfill start date (default: season Opening Day).",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        metavar="YYYY-MM-DD",
        help="Optional backfill end date (default: day after final completed game).",
    )
    parser.add_argument(
        "--origin",
        choices=("live", "backfill"),
        default="live",
        help="snapshot_origin value for single-date --as-of runs (default: live).",
    )
    parser.add_argument(
        "--model",
        choices=tuple(list_registered_models()),
        default=None,
        help="Optional registered model name override (default: production ensemble-v2).",
    )
    parser.add_argument(
        "--n-sims",
        type=int,
        default=DEFAULT_N_SIMS,
        help=f"Monte Carlo simulation draws for regular season (default: {DEFAULT_N_SIMS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for Monte Carlo simulation (default: 42).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass offseason no-op guard, live-snapshot backfill protection, or incomplete-season archive guard.",
    )
    parser.add_argument(
        "--overwrite-live",
        action="store_true",
        help="Backfill only: overwrite existing live snapshots without bypassing archive guards.",
    )
    parser.add_argument(
        "--storage",
        choices=("local", "r2"),
        default=os.environ.get("MLB_STORAGE_BACKEND", "local"),
        help="Storage backend: 'local' (LocalStorage) or 'r2' (Cloudflare R2 via R2_* env vars).",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=Path(os.environ.get("MLB_STORAGE_DIR", str(DEFAULT_STORAGE_DIR))),
        help="Root directory for LocalStorage (default: ./data or $MLB_STORAGE_DIR).",
    )
    args = parser.parse_args(argv)

    if args.backfill and args.season is None:
        parser.error("--backfill requires --season YYYY.")
    if args.backfill and args.archive_season:
        parser.error("Cannot combine --backfill and --archive-season in one invocation.")

    active_predictor_factory = (
        get_predictor_factory(args.model) if args.model is not None else predictor_factory
    )
    active_storage = (
        storage
        if storage is not None
        else _build_storage(args.storage, args.storage_dir)
    )
    provider_cm = nullcontext(provider) if provider is not None else MLBStatsAPIClient()

    with provider_cm as active_provider:
        if args.archive_season:
            for season in args.archive_season:
                teams, games = _fetch_normalized_season(season, active_provider)
                del teams
                if not args.force and not is_season_archive_complete(games):
                    raise ValueError(
                        f"Season {season} is not yet complete (unfinished regular-season games or "
                        "undecided World Series). Pass --force to archive an in-progress season."
                    )
                active_storage.write_bytes(
                    archive_games_key(season),
                    games_to_parquet_bytes(games),
                    content_type="application/octet-stream",
                )
                counts_by_type = Counter(g.game_type for g in games)
                counts_by_status = Counter(g.status for g in games)
                key = archive_games_key(season)
                dest = str(args.storage_dir / key) if isinstance(active_storage, LocalStorage) else key
                print(
                    f"Archived {season} -> {dest}: "
                    f"{len(games)} games (types={dict(sorted(counts_by_type.items()))}, "
                    f"statuses={dict(sorted(counts_by_status.items()))})",
                    flush=True,
                )

                def _box_progress(done: int, total: int, yr: int = season) -> None:
                    if done == total or done % 500 == 0:
                        print(f"  [{yr} boxscores] {done}/{total} fetched", flush=True)

                merged_boxes, fetched_boxes = sync_season_boxscores(
                    season,
                    games,
                    active_provider,
                    active_storage,
                    max_workers=12,
                    force=args.force,
                    progress_fn=_box_progress,
                )
                box_key = archive_boxscores_key(season)
                box_dest = str(args.storage_dir / box_key) if isinstance(active_storage, LocalStorage) else box_key
                print(
                    f"Archived {season} boxscores -> {box_dest}: "
                    f"{len(merged_boxes)} total ({fetched_boxes} newly fetched)",
                    flush=True,
                )
            return 0

        if args.backfill:
            def _log_progress(idx: int, total: int, d_str: str, phase: SeasonPhase) -> None:
                if idx == 1 or idx == total or idx % 25 == 0:
                    print(f"[{idx:3d}/{total}] backfilled {d_str} ({phase})", flush=True)

            results = run_backfill_season(
                season=args.season,
                provider=active_provider,
                storage=active_storage,
                predictor_factory=active_predictor_factory,
                start_date=args.start_date,
                end_date=args.end_date,
                n_sims=args.n_sims,
                seed=args.seed,
                force=args.force,
                overwrite_live=args.overwrite_live,
                progress_fn=_log_progress,
            )
            published_count = sum(1 for r in results if r.published)
            skipped_count = len(results) - published_count
            phases = Counter(r.season_phase for r in results if r.published)
            print(
                f"Backfill complete for {args.season}: {published_count} published, "
                f"{skipped_count} skipped (phases={dict(sorted(phases.items()))})"
            )
            return 0

        as_of = args.as_of if args.as_of is not None else _today_eastern_iso()
        result = run_single_date(
            as_of_date=as_of,
            provider=active_provider,
            storage=active_storage,
            predictor_factory=active_predictor_factory,
            snapshot_origin=args.origin,
            n_sims=args.n_sims,
            seed=args.seed,
            explicit_season=args.season,
            force=args.force,
        )
        if result.published:
            print(
                f"Published {result.as_of_date} (season={result.season}, "
                f"phase={result.season_phase}, games={result.upcoming_games_count}, "
                f"rev={result.latest_revision})"
            )
        else:
            print(
                f"No-op for {result.as_of_date} (season={result.season}, "
                f"phase={result.season_phase}): {result.skipped_reason}"
            )
        return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
