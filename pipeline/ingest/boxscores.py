"""Game-level MLB boxscore ingestion, normalization, and Parquet archiving.

Stores exact single-game counting stats (never MLB's season-to-date rate strings)
in an additive Parquet table keyed by `game_pk` (`archive/boxscores_{year}.parquet`),
keeping `archive/games_{year}.parquet` completely untouched.

Per side (`home_*` and `away_*`), captures:
  - Team Batting (`_bat_*`): PA, AB, R, H, 2B, 3B, HR, TB, BB, IBB, HBP, SO,
    SF, SH, GIDP, SB, CS, ground/fly/line/pop/air outs (exact inputs for rolling
    OBP, SLG, OPS, wOBA, ISO, BABIP, K%, BB%, HR%, GB/FB%).
  - Starting Pitcher (`_sp_*`): actual starter MLB `id` (fixing probable-pitcher
    late scratches), outs (3*IP), BF, R, ER, H, 2B, 3B, HR, SO, BB, IBB, HBP,
    pitches, strikes, ground/fly/line/pop/air outs (exact inputs for starter FIP,
    xFIP, K%, BB%, K-BB%, strike%, days rest, and pitch workload).
  - Bullpen (`_bp_*`): number of relievers used plus aggregated outs, BF, R, ER,
    H, HR, SO, BB, IBB, HBP, pitches, strikes, ground/air outs (for bullpen FIP
    and multi-day bullpen workload/fatigue).
  - Fielding/Misc (`_fld_*`): errors, wild pitches, passed balls.

Usage:
    python -m pipeline.ingest.boxscores --seasons 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026 --storage-dir data
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
from io import BytesIO
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.ingest.base import MLBDataProvider
from pipeline.ingest.mlb_api import MLBStatsAPIClient
from pipeline.ingest.normalize import load_archived_season
from pipeline.storage import (
    LocalStorage,
    R2Storage,
    Storage,
    archive_boxscores_key,
)


def _int_stat(mapping: dict[str, Any], *keys: str) -> int:
    for k in keys:
        val = mapping.get(k)
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                continue
    return 0


def _build_side_fields(prefix: str) -> list[pa.Field]:
    return [
        # Team batting
        pa.field(f"{prefix}_bat_pa", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_ab", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_r", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_h", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_2b", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_3b", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_hr", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_tb", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_bb", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_ibb", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_hbp", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_so", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_sf", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_sh", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_gidp", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_sb", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_cs", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_ground_outs", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_fly_outs", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_line_outs", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_pop_outs", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bat_air_outs", pa.int32(), nullable=False),
        # Starting pitcher
        pa.field(f"{prefix}_sp_id", pa.int64(), nullable=True),
        pa.field(f"{prefix}_sp_outs", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_bf", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_r", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_er", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_h", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_2b", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_3b", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_hr", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_so", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_bb", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_ibb", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_hbp", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_pitches", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_strikes", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_ground_outs", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_fly_outs", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_line_outs", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_pop_outs", pa.int32(), nullable=False),
        pa.field(f"{prefix}_sp_air_outs", pa.int32(), nullable=False),
        # Bullpen aggregate
        pa.field(f"{prefix}_bp_n_relievers", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bp_outs", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bp_bf", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bp_r", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bp_er", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bp_h", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bp_hr", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bp_so", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bp_bb", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bp_ibb", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bp_hbp", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bp_pitches", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bp_strikes", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bp_ground_outs", pa.int32(), nullable=False),
        pa.field(f"{prefix}_bp_air_outs", pa.int32(), nullable=False),
        # Fielding / misc
        pa.field(f"{prefix}_fld_errors", pa.int32(), nullable=False),
        pa.field(f"{prefix}_fld_wild_pitches", pa.int32(), nullable=False),
        pa.field(f"{prefix}_fld_passed_balls", pa.int32(), nullable=False),
    ]


BOXSCORES_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("game_pk", pa.int64(), nullable=False),
        pa.field("season", pa.int32(), nullable=False),
        *_build_side_fields("home"),
        *_build_side_fields("away"),
    ]
)


@dataclass(frozen=True)
class GameBoxscore:
    """Normalized single-game boxscore counting stats keyed by `game_pk`."""

    game_pk: int
    season: int

    # Home team batting
    home_bat_pa: int
    home_bat_ab: int
    home_bat_r: int
    home_bat_h: int
    home_bat_2b: int
    home_bat_3b: int
    home_bat_hr: int
    home_bat_tb: int
    home_bat_bb: int
    home_bat_ibb: int
    home_bat_hbp: int
    home_bat_so: int
    home_bat_sf: int
    home_bat_sh: int
    home_bat_gidp: int
    home_bat_sb: int
    home_bat_cs: int
    home_bat_ground_outs: int
    home_bat_fly_outs: int
    home_bat_line_outs: int
    home_bat_pop_outs: int
    home_bat_air_outs: int
    # Home starting pitcher
    home_sp_id: int | None
    home_sp_outs: int
    home_sp_bf: int
    home_sp_r: int
    home_sp_er: int
    home_sp_h: int
    home_sp_2b: int
    home_sp_3b: int
    home_sp_hr: int
    home_sp_so: int
    home_sp_bb: int
    home_sp_ibb: int
    home_sp_hbp: int
    home_sp_pitches: int
    home_sp_strikes: int
    home_sp_ground_outs: int
    home_sp_fly_outs: int
    home_sp_line_outs: int
    home_sp_pop_outs: int
    home_sp_air_outs: int
    # Home bullpen
    home_bp_n_relievers: int
    home_bp_outs: int
    home_bp_bf: int
    home_bp_r: int
    home_bp_er: int
    home_bp_h: int
    home_bp_hr: int
    home_bp_so: int
    home_bp_bb: int
    home_bp_ibb: int
    home_bp_hbp: int
    home_bp_pitches: int
    home_bp_strikes: int
    home_bp_ground_outs: int
    home_bp_air_outs: int
    # Home fielding/misc
    home_fld_errors: int
    home_fld_wild_pitches: int
    home_fld_passed_balls: int

    # Away team batting
    away_bat_pa: int
    away_bat_ab: int
    away_bat_r: int
    away_bat_h: int
    away_bat_2b: int
    away_bat_3b: int
    away_bat_hr: int
    away_bat_tb: int
    away_bat_bb: int
    away_bat_ibb: int
    away_bat_hbp: int
    away_bat_so: int
    away_bat_sf: int
    away_bat_sh: int
    away_bat_gidp: int
    away_bat_sb: int
    away_bat_cs: int
    away_bat_ground_outs: int
    away_bat_fly_outs: int
    away_bat_line_outs: int
    away_bat_pop_outs: int
    away_bat_air_outs: int
    # Away starting pitcher
    away_sp_id: int | None
    away_sp_outs: int
    away_sp_bf: int
    away_sp_r: int
    away_sp_er: int
    away_sp_h: int
    away_sp_2b: int
    away_sp_3b: int
    away_sp_hr: int
    away_sp_so: int
    away_sp_bb: int
    away_sp_ibb: int
    away_sp_hbp: int
    away_sp_pitches: int
    away_sp_strikes: int
    away_sp_ground_outs: int
    away_sp_fly_outs: int
    away_sp_line_outs: int
    away_sp_pop_outs: int
    away_sp_air_outs: int
    # Away bullpen
    away_bp_n_relievers: int
    away_bp_outs: int
    away_bp_bf: int
    away_bp_r: int
    away_bp_er: int
    away_bp_h: int
    away_bp_hr: int
    away_bp_so: int
    away_bp_bb: int
    away_bp_ibb: int
    away_bp_hbp: int
    away_bp_pitches: int
    away_bp_strikes: int
    away_bp_ground_outs: int
    away_bp_air_outs: int
    # Away fielding/misc
    away_fld_errors: int
    away_fld_wild_pitches: int
    away_fld_passed_balls: int


def _extract_side_stats(side: dict[str, Any], prefix: str) -> dict[str, Any]:
    team_stats = side.get("teamStats") or {}
    bat = team_stats.get("batting") or {}
    team_pitch = team_stats.get("pitching") or {}
    fld = team_stats.get("fielding") or {}

    players = side.get("players") or {}
    pitcher_ids: list[int] = [int(pid) for pid in (side.get("pitchers") or [])]

    sp_id: int | None = None
    sp_stats: dict[str, Any] = {}
    reliever_ids: list[int] = []

    if pitcher_ids:
        sp_id = pitcher_ids[0]
        reliever_ids = pitcher_ids[1:]
        sp_player = players.get(f"ID{sp_id}") or {}
        sp_stats = (sp_player.get("stats") or {}).get("pitching") or {}
    else:
        # Fallback: scan players for gamesStarted == 1 if pitchers list is absent.
        for p_obj in players.values():
            p_pitch = (p_obj.get("stats") or {}).get("pitching") or {}
            if _int_stat(p_pitch, "gamesStarted") >= 1:
                pid_raw = (p_obj.get("person") or {}).get("id")
                sp_id = int(pid_raw) if pid_raw is not None else None
                sp_stats = p_pitch
                break

    bp_totals = {
        "outs": 0,
        "bf": 0,
        "r": 0,
        "er": 0,
        "h": 0,
        "hr": 0,
        "so": 0,
        "bb": 0,
        "ibb": 0,
        "hbp": 0,
        "pitches": 0,
        "strikes": 0,
        "ground_outs": 0,
        "air_outs": 0,
    }
    for rpid in reliever_ids:
        rp_obj = players.get(f"ID{rpid}") or {}
        rp = (rp_obj.get("stats") or {}).get("pitching") or {}
        bp_totals["outs"] += _int_stat(rp, "outs")
        bp_totals["bf"] += _int_stat(rp, "battersFaced")
        bp_totals["r"] += _int_stat(rp, "runs")
        bp_totals["er"] += _int_stat(rp, "earnedRuns")
        bp_totals["h"] += _int_stat(rp, "hits")
        bp_totals["hr"] += _int_stat(rp, "homeRuns")
        bp_totals["so"] += _int_stat(rp, "strikeOuts")
        bp_totals["bb"] += _int_stat(rp, "baseOnBalls")
        bp_totals["ibb"] += _int_stat(rp, "intentionalWalks")
        bp_totals["hbp"] += _int_stat(rp, "hitByPitch", "hitBatsmen")
        bp_totals["pitches"] += _int_stat(rp, "pitchesThrown", "numberOfPitches")
        bp_totals["strikes"] += _int_stat(rp, "strikes")
        bp_totals["ground_outs"] += _int_stat(rp, "groundOuts")
        bp_totals["air_outs"] += _int_stat(rp, "airOuts")

    return {
        # Team batting
        f"{prefix}_bat_pa": _int_stat(bat, "plateAppearances"),
        f"{prefix}_bat_ab": _int_stat(bat, "atBats"),
        f"{prefix}_bat_r": _int_stat(bat, "runs"),
        f"{prefix}_bat_h": _int_stat(bat, "hits"),
        f"{prefix}_bat_2b": _int_stat(bat, "doubles"),
        f"{prefix}_bat_3b": _int_stat(bat, "triples"),
        f"{prefix}_bat_hr": _int_stat(bat, "homeRuns"),
        f"{prefix}_bat_tb": _int_stat(bat, "totalBases"),
        f"{prefix}_bat_bb": _int_stat(bat, "baseOnBalls"),
        f"{prefix}_bat_ibb": _int_stat(bat, "intentionalWalks"),
        f"{prefix}_bat_hbp": _int_stat(bat, "hitByPitch"),
        f"{prefix}_bat_so": _int_stat(bat, "strikeOuts"),
        f"{prefix}_bat_sf": _int_stat(bat, "sacFlies"),
        f"{prefix}_bat_sh": _int_stat(bat, "sacBunts"),
        f"{prefix}_bat_gidp": _int_stat(bat, "groundIntoDoublePlay"),
        f"{prefix}_bat_sb": _int_stat(bat, "stolenBases"),
        f"{prefix}_bat_cs": _int_stat(bat, "caughtStealing"),
        f"{prefix}_bat_ground_outs": _int_stat(bat, "groundOuts"),
        f"{prefix}_bat_fly_outs": _int_stat(bat, "flyOuts"),
        f"{prefix}_bat_line_outs": _int_stat(bat, "lineOuts"),
        f"{prefix}_bat_pop_outs": _int_stat(bat, "popOuts"),
        f"{prefix}_bat_air_outs": _int_stat(bat, "airOuts"),
        # Starting pitcher
        f"{prefix}_sp_id": sp_id,
        f"{prefix}_sp_outs": _int_stat(sp_stats, "outs"),
        f"{prefix}_sp_bf": _int_stat(sp_stats, "battersFaced"),
        f"{prefix}_sp_r": _int_stat(sp_stats, "runs"),
        f"{prefix}_sp_er": _int_stat(sp_stats, "earnedRuns"),
        f"{prefix}_sp_h": _int_stat(sp_stats, "hits"),
        f"{prefix}_sp_2b": _int_stat(sp_stats, "doubles"),
        f"{prefix}_sp_3b": _int_stat(sp_stats, "triples"),
        f"{prefix}_sp_hr": _int_stat(sp_stats, "homeRuns"),
        f"{prefix}_sp_so": _int_stat(sp_stats, "strikeOuts"),
        f"{prefix}_sp_bb": _int_stat(sp_stats, "baseOnBalls"),
        f"{prefix}_sp_ibb": _int_stat(sp_stats, "intentionalWalks"),
        f"{prefix}_sp_hbp": _int_stat(sp_stats, "hitByPitch", "hitBatsmen"),
        f"{prefix}_sp_pitches": _int_stat(sp_stats, "pitchesThrown", "numberOfPitches"),
        f"{prefix}_sp_strikes": _int_stat(sp_stats, "strikes"),
        f"{prefix}_sp_ground_outs": _int_stat(sp_stats, "groundOuts"),
        f"{prefix}_sp_fly_outs": _int_stat(sp_stats, "flyOuts"),
        f"{prefix}_sp_line_outs": _int_stat(sp_stats, "lineOuts"),
        f"{prefix}_sp_pop_outs": _int_stat(sp_stats, "popOuts"),
        f"{prefix}_sp_air_outs": _int_stat(sp_stats, "airOuts"),
        # Bullpen aggregate
        f"{prefix}_bp_n_relievers": len(reliever_ids),
        f"{prefix}_bp_outs": bp_totals["outs"],
        f"{prefix}_bp_bf": bp_totals["bf"],
        f"{prefix}_bp_r": bp_totals["r"],
        f"{prefix}_bp_er": bp_totals["er"],
        f"{prefix}_bp_h": bp_totals["h"],
        f"{prefix}_bp_hr": bp_totals["hr"],
        f"{prefix}_bp_so": bp_totals["so"],
        f"{prefix}_bp_bb": bp_totals["bb"],
        f"{prefix}_bp_ibb": bp_totals["ibb"],
        f"{prefix}_bp_hbp": bp_totals["hbp"],
        f"{prefix}_bp_pitches": bp_totals["pitches"],
        f"{prefix}_bp_strikes": bp_totals["strikes"],
        f"{prefix}_bp_ground_outs": bp_totals["ground_outs"],
        f"{prefix}_bp_air_outs": bp_totals["air_outs"],
        # Fielding / misc
        f"{prefix}_fld_errors": _int_stat(fld, "errors"),
        f"{prefix}_fld_wild_pitches": _int_stat(team_pitch, "wildPitches"),
        f"{prefix}_fld_passed_balls": _int_stat(fld, "passedBall") or _int_stat(team_pitch, "passedBall"),
    }


def normalize_boxscore(game_pk: int, season: int, raw: dict[str, Any]) -> GameBoxscore:
    """Normalize a raw MLB `/game/{game_pk}/boxscore` response into a `GameBoxscore`."""
    teams = raw.get("teams")
    if not isinstance(teams, dict) or "home" not in teams or "away" not in teams:
        raise ValueError(f"Malformed boxscore payload for game_pk={game_pk}: missing teams.home/away")
    data: dict[str, Any] = {"game_pk": int(game_pk), "season": int(season)}
    data.update(_extract_side_stats(teams["home"], "home"))
    data.update(_extract_side_stats(teams["away"], "away"))
    return GameBoxscore(**data)


def boxscores_to_parquet_bytes(rows: Sequence[GameBoxscore]) -> bytes:
    """Serialize GameBoxscore records to zstd-compressed Parquet bytes."""
    sorted_rows = sorted(rows, key=lambda r: r.game_pk)
    col_names = [f.name for f in fields(GameBoxscore)]
    if sorted_rows:
        dicts = [asdict(r) for r in sorted_rows]
        columns = {name: [d[name] for d in dicts] for name in col_names}
    else:
        columns = {name: [] for name in col_names}

    table = pa.Table.from_pydict(columns, schema=BOXSCORES_PARQUET_SCHEMA)
    buf = BytesIO()
    pq.write_table(table, buf, compression="zstd")
    return buf.getvalue()


def boxscores_from_parquet_bytes(data: bytes) -> list[GameBoxscore]:
    """Deserialize Parquet bytes into a list of GameBoxscore records."""
    table = pq.read_table(BytesIO(data))
    return [GameBoxscore(**row) for row in table.to_pylist()]


def load_archived_boxscores(season: int, storage: Storage) -> dict[int, GameBoxscore]:
    """Load `archive/boxscores_{season}.parquet` as `{game_pk: GameBoxscore}`."""
    key = archive_boxscores_key(season)
    rows = boxscores_from_parquet_bytes(storage.read_bytes(key))
    return {r.game_pk: r for r in rows}


def sync_season_boxscores(
    season: int,
    games: Sequence[Any],
    provider: MLBDataProvider,
    storage: Storage,
    *,
    max_workers: int = 10,
    force: bool = False,
    persist: bool = True,
    progress_fn: Callable[[int, int], None] | None = None,
) -> tuple[dict[int, GameBoxscore], int]:
    """Incrementally fetch and persist missing boxscores for completed games in `games`.

    Loads any existing `archive/boxscores_{season}.parquet` from `storage`, fetches
    only `status == "final"` games not already archived, merges them, and writes the
    updated Parquet back to `storage` when `persist=True` and new games were fetched.

    If `provider.fetch_boxscore` raises `NotImplementedError` (e.g. mock unit-test
    providers), returns whatever is already cached in `storage` without error.

    Returns `(boxscores_by_game_pk, newly_fetched_count)`.
    """
    final_pks = sorted({int(g.game_pk) for g in games if getattr(g, "status", None) == "final"})

    key = archive_boxscores_key(season)
    existing: dict[int, GameBoxscore] = {}
    if not force and storage.exists(key):
        existing = load_archived_boxscores(season, storage)

    missing_pks = [pk for pk in final_pks if pk not in existing]
    if not missing_pks:
        return (existing, 0)

    fetched: dict[int, GameBoxscore] = {}
    failed_pks: list[tuple[int, str]] = []
    total_missing = len(missing_pks)

    def _fetch_and_norm(pk: int) -> GameBoxscore:
        raw = provider.fetch_boxscore(pk)
        return normalize_boxscore(pk, season, raw)

    try:
        workers = max(1, max_workers)
        if workers == 1 or total_missing == 1:
            for idx, pk in enumerate(missing_pks, start=1):
                try:
                    row = _fetch_and_norm(pk)
                    fetched[row.game_pk] = row
                except NotImplementedError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    failed_pks.append((pk, f"{type(exc).__name__}: {exc}"))
                if progress_fn is not None:
                    progress_fn(idx, total_missing)
        else:
            # Probe first game before spinning up worker pool so NotImplementedError fails fast.
            try:
                first_row = _fetch_and_norm(missing_pks[0])
                fetched[first_row.game_pk] = first_row
            except NotImplementedError:
                raise
            except Exception as exc:  # noqa: BLE001
                failed_pks.append((missing_pks[0], f"{type(exc).__name__}: {exc}"))
            if progress_fn is not None:
                progress_fn(1, total_missing)

            remaining = missing_pks[1:]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_to_pk = {pool.submit(_fetch_and_norm, pk): pk for pk in remaining}
                completed = 1
                for fut in as_completed(fut_to_pk):
                    pk = fut_to_pk[fut]
                    try:
                        row = fut.result()
                        fetched[row.game_pk] = row
                    except NotImplementedError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        failed_pks.append((pk, f"{type(exc).__name__}: {exc}"))
                    completed += 1
                    if progress_fn is not None:
                        progress_fn(completed, total_missing)
    except NotImplementedError:
        return (existing, 0)

    if failed_pks:
        sample = ", ".join(f"{pk} ({err})" for pk, err in failed_pks[:5])
        suffix = f" (+{len(failed_pks) - 5} more)" if len(failed_pks) > 5 else ""
        import logging

        logging.getLogger(__name__).warning(
            "Failed to fetch %d/%d boxscore(s) for season %d (persisting %d succeeded): %s%s",
            len(failed_pks),
            total_missing,
            season,
            len(fetched),
            sample,
            suffix,
        )

    merged = {**existing, **fetched}
    if persist and (fetched or (force and not failed_pks)):
        storage.write_bytes(
            key,
            boxscores_to_parquet_bytes(list(merged.values())),
            content_type="application/octet-stream",
        )
    return (merged, len(fetched))


def archive_season_boxscores(
    season: int,
    provider: MLBDataProvider,
    storage: Storage,
    *,
    max_workers: int = 10,
    force: bool = False,
    progress_fn: Callable[[int, int], None] | None = None,
) -> tuple[int, int]:
    """Fetch and archive boxscores for all final games in `archive/games_{season}.parquet`.

    Resumable & incremental: if `archive/boxscores_{season}.parquet` already exists
    and `force=False`, only missing `game_pk`s are fetched and merged.

    Returns `(fetched_count, total_count)`.
    """
    games = load_archived_season(season, storage)
    merged, fetched_count = sync_season_boxscores(
        season,
        games,
        provider,
        storage,
        max_workers=max_workers,
        force=force,
        persist=True,
        progress_fn=progress_fn,
    )
    return (fetched_count, len(merged))


def main(
    argv: list[str] | None = None,
    *,
    provider: MLBDataProvider | None = None,
    storage: Storage | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Archive single-game MLB boxscore stats into archive/boxscores_{YYYY}.parquet."
    )
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        required=True,
        metavar="YYYY",
        help="Season year(s) to archive boxscores for (requires archive/games_{YYYY}.parquet).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=10,
        help="Concurrent HTTP workers for MLB boxscore fetches (default: 10).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch all boxscores even if archive/boxscores_{YYYY}.parquet already exists.",
    )
    parser.add_argument(
        "--storage",
        choices=("local", "r2"),
        default=os.environ.get("MLB_STORAGE_BACKEND", "local"),
        help="Storage backend: 'local' (default) or 'r2'.",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=Path(os.environ.get("MLB_STORAGE_DIR", "data")),
        help="Root directory for LocalStorage (default: ./data).",
    )
    args = parser.parse_args(argv)

    if storage is not None:
        active_storage = storage
    elif args.storage == "r2":
        active_storage = R2Storage.from_env()
    else:
        active_storage = LocalStorage(args.storage_dir)

    provider_cm = nullcontext(provider) if provider is not None else MLBStatsAPIClient()
    with provider_cm as active_provider:
        for season in args.seasons:
            t0 = time.perf_counter()

            def _progress(done: int, total: int, _s: int = season) -> None:
                if done == total or done % 500 == 0:
                    print(f"  [{_s}] {done}/{total} boxscores fetched...", flush=True)

            fetched, total = archive_season_boxscores(
                season,
                active_provider,
                active_storage,
                max_workers=args.workers,
                force=args.force,
                progress_fn=_progress,
            )
            dt = time.perf_counter() - t0
            print(
                f"Boxscores {season}: {fetched} newly fetched, {total} total archived "
                f"({dt:.1f}s)",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
