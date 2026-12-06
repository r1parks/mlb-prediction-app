/**
 * AUTO-GENERATED FROM docs/schema.json — DO NOT EDIT MANUALLY.
 * Run `python3 scripts/sync_ts_types.py` after modifying docs/schema.json.
 */

/** Calendar date in YYYY-MM-DD format. */
export type IsoDate = string;

/** ISO-8601 timestamp with timezone offset or trailing Z. */
export type IsoDateTime = string;

/** Season-scoped uppercase MLB club abbreviation (e.g., NYY, BAL, ATH, KC). */
export type TeamAbbr = string;

/** Lifecycle phase of the active MLB season. */
export type SeasonPhase = "preseason" | "regular_season" | "postseason" | "offseason";

/** Provenance of the snapshot: published live on the date or backfilled from finalized schedules. */
export type SnapshotOrigin = "live" | "backfill";

/** MLB league code. */
export type League = "AL" | "NL";

/** MLB division name. */
export type Division = "AL East" | "AL Central" | "AL West" | "NL East" | "NL Central" | "NL West";

/** Model-agnostic per-team numeric diagnostics emitted by Predictor.get_team_metrics() (e.g., {"elo": 1568.2}). */
export type ModelMetrics = Record<string, number>;

/** Current record, schedule remainder, and projected outcomes for a single MLB club. */
export interface TeamStanding {
  /** MLB Stats API numeric team identifier. */
  team_id: number;
  abbr: TeamAbbr;
  /** Full club name (e.g., New York Yankees). */
  name: string;
  league: League;
  division: Division;
  /** Completed regular-season wins before as_of_date. */
  wins: number;
  /** Completed regular-season losses before as_of_date. */
  losses: number;
  /** Unplayed non-cancelled regular-season games remaining. */
  remaining_games: number;
  /** Season-to-date regular-season run differential (runs scored minus runs allowed). */
  run_diff: number;
  /** Projected end-of-season wins (serialized to 2 decimals). */
  proj_wins: number;
  /** Projected end-of-season losses, equal to total_games - proj_wins (serialized to 2 decimals). */
  proj_losses: number;
  /** Probability of winning the division (serialized to 6 decimals). */
  div_prob: number;
  /** Probability of qualifying for the postseason (serialized to 6 decimals). */
  playoff_prob: number;
  /** Probability of winning the World Series (serialized to 6 decimals). */
  ws_prob: number;
  model_metrics: ModelMetrics;
}

/** Schema for snapshots/{YYYY-MM-DD}/standings.json. */
export interface StandingsSnapshot {
  generated_at: IsoDateTime;
  as_of_date: IsoDate;
  /** Active MLB season year. */
  season: number;
  season_phase: SeasonPhase;
  snapshot_origin: SnapshotOrigin;
  /** Identifier of the prediction model that generated this snapshot (e.g., elo-v1). */
  model_version: string;
  /** All 30 MLB clubs. */
  teams: TeamStanding[];
}

/** Upcoming scheduled game within the rolling 7-day window with resolved clubs and home win probability. */
export interface ScheduledGame {
  /** Unique MLB Stats API game primary key. */
  game_pk: number;
  date: IsoDate;
  game_datetime: IsoDateTime;
  /** True when first-pitch time is TBD (e.g., Game 2 of a traditional doubleheader). */
  start_time_tbd: boolean;
  /** Game number on the date (1 for standard games or DH Game 1; 2 for DH Game 2). */
  game_number: number;
  /** MLB Stats API team ID for the home club. */
  home_team_id: number;
  home_abbr: TeamAbbr;
  /** MLB Stats API team ID for the away club. */
  away_team_id: number;
  away_abbr: TeamAbbr;
  /** Predicted probability that the home club wins, strictly within (0, 1) and serialized to 6 decimals. */
  home_win_prob: number;
}

/** Schema for snapshots/{YYYY-MM-DD}/games.json (rolling 7-day window). */
export interface GamesSnapshot {
  generated_at: IsoDateTime;
  as_of_date: IsoDate;
  season_phase: SeasonPhase;
  snapshot_origin: SnapshotOrigin;
  /** Upcoming games over the rolling 7-day window; may be empty in offseason or between playoff rounds. */
  games: ScheduledGame[];
}

/** Schema for snapshots/index.json — single atomic pointer to the latest published snapshot and available historical dates. */
export interface SnapshotIndex {
  updated_at: IsoDateTime;
  latest_date: IsoDate;
  /** Revision token appended as ?v={latest_revision} to avoid stale CDN pairs on same-day reruns (e.g., 20270615T090000Z). */
  latest_revision: string;
  /** Sorted list of available snapshot dates in YYYY-MM-DD format. */
  dates: IsoDate[];
}
