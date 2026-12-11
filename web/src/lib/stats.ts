import type { CSSProperties } from "react";
import type { TeamStanding } from "../types";
import {
  DASH,
  formatExpectedRecord,
  formatFip,
  formatPerGame,
  formatPercent,
  formatSignedPerGame,
  formatSignedPercent,
  formatWinPct,
  formatWoba,
} from "./format";

export type StatDirection = "higher" | "lower";

export interface StatMetricSpec {
  id: string;
  label: string;
  direction: StatDirection;
  /** Difference magnitude corresponding to 100% green gradient intensity. */
  fullScale: number;
  /** Decimal precision matching the formatted display value so displayed ties stay neutral. */
  displayDecimals: number;
  getValue: (team: TeamStanding) => number | null;
  format: (team: TeamStanding) => string;
}

export interface StatTableGroup {
  id: string;
  title: string;
  metrics: readonly StatMetricSpec[];
}

function getTeamStats(team: TeamStanding) {
  // Defensive access so cached pre-V2 snapshots render "—" cleanly instead of crashing.
  return (team as Partial<TeamStanding>).team_stats ?? null;
}

export function getStrengthRating(team: TeamStanding): number | null {
  const sr = (team as Partial<TeamStanding>).strength_rating;
  return typeof sr === "number" && Number.isFinite(sr) ? sr : null;
}

export const SHARED_STAT_GROUPS: readonly StatTableGroup[] = [
  {
    id: "record-projections",
    title: "Record & Projections",
    metrics: [
      {
        id: "record",
        label: "W–L (Win %)",
        direction: "higher",
        fullScale: 0.25,
        displayDecimals: 3,
        getValue: (t) => {
          const ts = getTeamStats(t);
          if (ts && ts.win_pct !== null) return ts.win_pct;
          const gp = t.wins + t.losses;
          return gp > 0 ? t.wins / gp : null;
        },
        format: (t) => {
          const gp = t.wins + t.losses;
          if (gp === 0) return `0–0 (${DASH})`;
          const ts = getTeamStats(t);
          const pct = ts?.win_pct ?? t.wins / gp;
          return `${t.wins}–${t.losses} (${formatWinPct(pct)})`;
        },
      },
      {
        id: "strength_rating",
        label: "Strength Rating",
        direction: "higher",
        fullScale: 0.15,
        displayDecimals: 3,
        getValue: (t) => getStrengthRating(t),
        format: (t) => formatPercent(getStrengthRating(t)),
      },
      {
        id: "proj_wins",
        label: "Proj W–L",
        direction: "higher",
        fullScale: 24,
        displayDecimals: 1,
        getValue: (t) => t.proj_wins,
        format: (t) => formatExpectedRecord(t.proj_wins, t.proj_losses),
      },
      {
        id: "div_prob",
        label: "Div %",
        direction: "higher",
        fullScale: 0.65,
        displayDecimals: 3,
        getValue: (t) => t.div_prob,
        format: (t) => formatPercent(t.div_prob),
      },
      {
        id: "playoff_prob",
        label: "Playoff %",
        direction: "higher",
        fullScale: 0.65,
        displayDecimals: 3,
        getValue: (t) => t.playoff_prob,
        format: (t) => formatPercent(t.playoff_prob),
      },
      {
        id: "ws_prob",
        label: "WS %",
        direction: "higher",
        fullScale: 0.2,
        displayDecimals: 3,
        getValue: (t) => t.ws_prob,
        format: (t) => formatPercent(t.ws_prob),
      },
    ],
  },
  {
    id: "batting",
    title: "Batting",
    metrics: [
      {
        id: "runs_per_game",
        label: "Runs / G",
        direction: "higher",
        fullScale: 1.5,
        displayDecimals: 2,
        getValue: (t) => getTeamStats(t)?.runs_per_game ?? null,
        format: (t) => formatPerGame(getTeamStats(t)?.runs_per_game),
      },
      {
        id: "hits_per_game",
        label: "Hits / G",
        direction: "higher",
        fullScale: 1.8,
        displayDecimals: 2,
        getValue: (t) => getTeamStats(t)?.hits_per_game ?? null,
        format: (t) => formatPerGame(getTeamStats(t)?.hits_per_game),
      },
      {
        id: "woba",
        label: "wOBA",
        direction: "higher",
        fullScale: 0.05,
        displayDecimals: 3,
        getValue: (t) => getTeamStats(t)?.woba ?? null,
        format: (t) => formatWoba(getTeamStats(t)?.woba),
      },
    ],
  },
  {
    id: "pitching-defense",
    title: "Pitching & Defense",
    metrics: [
      {
        id: "runs_allowed_per_game",
        label: "Runs Allowed / G",
        direction: "lower",
        fullScale: 1.5,
        displayDecimals: 2,
        getValue: (t) => getTeamStats(t)?.runs_allowed_per_game ?? null,
        format: (t) => formatPerGame(getTeamStats(t)?.runs_allowed_per_game),
      },
      {
        id: "run_diff_per_game",
        label: "Run Diff / G",
        direction: "higher",
        fullScale: 2.2,
        displayDecimals: 2,
        getValue: (t) => getTeamStats(t)?.run_diff_per_game ?? null,
        format: (t) => formatSignedPerGame(getTeamStats(t)?.run_diff_per_game),
      },
      {
        id: "pitch_fip",
        label: "FIP",
        direction: "lower",
        fullScale: 1.1,
        displayDecimals: 2,
        getValue: (t) => getTeamStats(t)?.pitch_fip ?? null,
        format: (t) => formatFip(getTeamStats(t)?.pitch_fip),
      },
      {
        id: "pitch_k_bb_pct",
        label: "K–BB%",
        direction: "higher",
        fullScale: 0.08,
        displayDecimals: 3,
        getValue: (t) => getTeamStats(t)?.pitch_k_bb_pct ?? null,
        format: (t) => formatSignedPercent(getTeamStats(t)?.pitch_k_bb_pct),
      },
      {
        id: "errors_per_game",
        label: "Errors / G",
        direction: "lower",
        fullScale: 0.35,
        displayDecimals: 2,
        getValue: (t) => getTeamStats(t)?.errors_per_game ?? null,
        format: (t) => formatPerGame(getTeamStats(t)?.errors_per_game),
      },
    ],
  },
];

export interface ComparisonHighlight {
  winner: "away" | "home" | "tie";
  intensity: number;
  awayStyle?: CSSProperties;
  homeStyle?: CSSProperties;
}

function roundToDecimals(value: number, decimals: number): number {
  const factor = Math.pow(10, decimals);
  return Math.round(value * factor) / factor;
}

/** Minimum fraction of `fullScale` required before applying green highlight shading. */
export const MIN_HIGHLIGHT_RATIO = 0.05;

/**
 * Compute continuous green-gradient cell highlighting for the better stat in a matchup row.
 * Trivial gaps (<5% of fullScale), ties at displayed precision, and missing/preseason ("—")
 * values stay neutral; meaningful edges scale smoothly from pale green to vibrant green.
 */
export function computeMatchupHighlight(
  awayVal: number | null,
  homeVal: number | null,
  direction: StatDirection,
  fullScale: number,
  displayDecimals?: number
): ComparisonHighlight {
  if (
    awayVal === null ||
    homeVal === null ||
    !Number.isFinite(awayVal) ||
    !Number.isFinite(homeVal)
  ) {
    return { winner: "tie", intensity: 0 };
  }

  const awayCmp =
    displayDecimals !== undefined ? roundToDecimals(awayVal, displayDecimals) : awayVal;
  const homeCmp =
    displayDecimals !== undefined ? roundToDecimals(homeVal, displayDecimals) : homeVal;

  const diff = Math.abs(awayCmp - homeCmp);
  if (diff < 1e-9 || fullScale <= 0) {
    return { winner: "tie", intensity: 0 };
  }

  const ratio = diff / fullScale;
  if (ratio < MIN_HIGHLIGHT_RATIO) {
    return { winner: "tie", intensity: 0 };
  }

  const awayWins = direction === "higher" ? awayCmp > homeCmp : awayCmp < homeCmp;
  const rawIntensity = Math.min(
    1,
    (ratio - MIN_HIGHLIGHT_RATIO) / (1 - MIN_HIGHLIGHT_RATIO)
  );
  // Smooth perceptual ramp from pale green (0.08 alpha) to vibrant green (0.50 alpha)
  const alpha = 0.08 + 0.42 * Math.pow(rawIntensity, 0.85);
  const style: CSSProperties = {
    backgroundColor: `rgba(34, 197, 94, ${alpha.toFixed(3)})`,
    color: rawIntensity >= 0.45 ? "#0b361e" : "#143d24",
    fontWeight: rawIntensity >= 0.25 ? 600 : 500,
  };

  return awayWins
    ? { winner: "away", intensity: rawIntensity, awayStyle: style }
    : { winner: "home", intensity: rawIntensity, homeStyle: style };
}
