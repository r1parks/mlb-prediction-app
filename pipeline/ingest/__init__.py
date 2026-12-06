"""Data ingestion providers, schedule normalization, and Parquet archiving."""

from pipeline.ingest.base import DEFAULT_GAME_TYPES, VALID_GAME_TYPES, MLBDataProvider
from pipeline.ingest.mlb_api import MLBStatsAPIClient
from pipeline.ingest.normalize import (
    GAMES_PARQUET_SCHEMA,
    Game,
    Team,
    archive_season,
    filter_resolved_games,
    games_to_parquet_bytes,
    is_resolved_matchup,
    load_archived_season,
    normalize_game_status,
    normalize_schedule,
    normalize_teams,
    parquet_bytes_to_games,
)

__all__ = [
    "DEFAULT_GAME_TYPES",
    "GAMES_PARQUET_SCHEMA",
    "Game",
    "MLBDataProvider",
    "MLBStatsAPIClient",
    "Team",
    "VALID_GAME_TYPES",
    "archive_season",
    "filter_resolved_games",
    "games_to_parquet_bytes",
    "is_resolved_matchup",
    "load_archived_season",
    "normalize_game_status",
    "normalize_schedule",
    "normalize_teams",
    "parquet_bytes_to_games",
]
