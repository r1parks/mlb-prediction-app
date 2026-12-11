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
  /** Difference magnitude corresponding to 100% green gradient intensity in head-to-head matchups. */
  fullScale: number;
  /** Decimal precision matching the formatted display value so displayed ties stay neutral. */
  displayDecimals: number;
  getValue: (team: TeamStanding) => number | null;
  format: (team: TeamStanding) => string;
  formatLeagueAvg: (avg: number | null) => string;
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
        formatLeagueAvg: (avg) => formatWinPct(avg),
      },
      {
        id: "strength_rating",
        label: "Strength Rating",
        direction: "higher",
        fullScale: 0.15,
        displayDecimals: 3,
        getValue: (t) => getStrengthRating(t),
        format: (t) => formatPercent(getStrengthRating(t)),
        formatLeagueAvg: (avg) => formatPercent(avg),
      },
      {
        id: "proj_wins",
        label: "Proj W–L",
        direction: "higher",
        fullScale: 24,
        displayDecimals: 1,
        getValue: (t) => t.proj_wins,
        format: (t) => formatExpectedRecord(t.proj_wins, t.proj_losses),
        formatLeagueAvg: (avg) =>
          avg === null || !Number.isFinite(avg)
            ? DASH
            : formatExpectedRecord(avg, Math.max(0, 162 - avg)),
      },
      {
        id: "div_prob",
        label: "Div %",
        direction: "higher",
        fullScale: 0.65,
        displayDecimals: 3,
        getValue: (t) => t.div_prob,
        format: (t) => formatPercent(t.div_prob),
        formatLeagueAvg: (avg) => formatPercent(avg),
      },
      {
        id: "playoff_prob",
        label: "Playoff %",
        direction: "higher",
        fullScale: 0.65,
        displayDecimals: 3,
        getValue: (t) => t.playoff_prob,
        format: (t) => formatPercent(t.playoff_prob),
        formatLeagueAvg: (avg) => formatPercent(avg),
      },
      {
        id: "ws_prob",
        label: "WS %",
        direction: "higher",
        fullScale: 0.2,
        displayDecimals: 3,
        getValue: (t) => t.ws_prob,
        format: (t) => formatPercent(t.ws_prob),
        formatLeagueAvg: (avg) => formatPercent(avg),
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
        formatLeagueAvg: (avg) => formatPerGame(avg),
      },
      {
        id: "hits_per_game",
        label: "Hits / G",
        direction: "higher",
        fullScale: 1.8,
        displayDecimals: 2,
        getValue: (t) => getTeamStats(t)?.hits_per_game ?? null,
        format: (t) => formatPerGame(getTeamStats(t)?.hits_per_game),
        formatLeagueAvg: (avg) => formatPerGame(avg),
      },
      {
        id: "woba",
        label: "wOBA",
        direction: "higher",
        fullScale: 0.05,
        displayDecimals: 3,
        getValue: (t) => getTeamStats(t)?.woba ?? null,
        format: (t) => formatWoba(getTeamStats(t)?.woba),
        formatLeagueAvg: (avg) => formatWoba(avg),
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
        formatLeagueAvg: (avg) => formatPerGame(avg),
      },
      {
        id: "run_diff_per_game",
        label: "Run Diff / G",
        direction: "higher",
        fullScale: 2.2,
        displayDecimals: 2,
        getValue: (t) => getTeamStats(t)?.run_diff_per_game ?? null,
        format: (t) => formatSignedPerGame(getTeamStats(t)?.run_diff_per_game),
        formatLeagueAvg: (avg) => formatSignedPerGame(avg),
      },
      {
        id: "pitch_fip",
        label: "FIP",
        direction: "lower",
        fullScale: 1.1,
        displayDecimals: 2,
        getValue: (t) => getTeamStats(t)?.pitch_fip ?? null,
        format: (t) => formatFip(getTeamStats(t)?.pitch_fip),
        formatLeagueAvg: (avg) => formatFip(avg),
      },
      {
        id: "pitch_k_bb_pct",
        label: "K–BB%",
        direction: "higher",
        fullScale: 0.08,
        displayDecimals: 3,
        getValue: (t) => getTeamStats(t)?.pitch_k_bb_pct ?? null,
        format: (t) => formatSignedPercent(getTeamStats(t)?.pitch_k_bb_pct),
        formatLeagueAvg: (avg) => formatSignedPercent(avg),
      },
      {
        id: "errors_per_game",
        label: "Errors / G",
        direction: "lower",
        fullScale: 0.35,
        displayDecimals: 2,
        getValue: (t) => getTeamStats(t)?.errors_per_game ?? null,
        format: (t) => formatPerGame(getTeamStats(t)?.errors_per_game),
        formatLeagueAvg: (avg) => formatPerGame(avg),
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

export interface TeamStatHighlight {
  polarity: "above" | "below" | "neutral";
  intensity: number;
  style?: CSSProperties;
}

function roundToDecimals(value: number, decimals: number): number {
  const factor = Math.pow(10, decimals);
  return Math.round(value * factor) / factor;
}

/** Minimum fraction of scale required before applying green/red highlight shading. */
export const MIN_HIGHLIGHT_RATIO = 0.05;

/**
 * Compute unweighted MLB league averages across all clubs in the snapshot for every shared metric.
 * Returns `null` for metrics where no club has data yet (e.g., preseason 0–0).
 */
export function computeLeagueAverages(
  teams: readonly TeamStanding[]
): Record<string, number | null> {
  const averages: Record<string, number | null> = {};
  for (const group of SHARED_STAT_GROUPS) {
    for (const metric of group.metrics) {
      let sum = 0;
      let count = 0;
      for (const team of teams) {
        const val = metric.getValue(team);
        if (val !== null && Number.isFinite(val)) {
          sum += val;
          count += 1;
        }
      }
      averages[metric.id] = count > 0 ? sum / count : null;
    }
  }
  return averages;
}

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

/**
 * Compute continuous green/red gradient highlighting for a single team's stat relative to
 * MLB league average. Green indicates better than average (respecting lower-is-better stats
 * like Runs Allowed/G, FIP, Errors/G); red indicates worse than average; close-to-average
 * values (<5% of half-spread scale) and missing/preseason values stay neutral.
 */
export function computeTeamStatHighlight(
  teamVal: number | null,
  leagueAvg: number | null,
  direction: StatDirection,
  fullScale: number,
  displayDecimals?: number
): TeamStatHighlight {
  if (
    teamVal === null ||
    leagueAvg === null ||
    !Number.isFinite(teamVal) ||
    !Number.isFinite(leagueAvg) ||
    fullScale <= 0
  ) {
    return { polarity: "neutral", intensity: 0 };
  }

  const teamCmp =
    displayDecimals !== undefined ? roundToDecimals(teamVal, displayDecimals) : teamVal;
  const avgCmp =
    displayDecimals !== undefined ? roundToDecimals(leagueAvg, displayDecimals) : leagueAvg;

  const diff = Math.abs(teamCmp - avgCmp);
  if (diff < 1e-9) {
    return { polarity: "neutral", intensity: 0 };
  }

  // Distance from league average to elite/poor is ~half the head-to-head team-vs-team fullScale.
  const teamScale = fullScale * 0.5;
  const ratio = diff / teamScale;
  if (ratio < MIN_HIGHLIGHT_RATIO) {
    return { polarity: "neutral", intensity: 0 };
  }

  const isBetter = direction === "higher" ? teamCmp > avgCmp : teamCmp < avgCmp;
  const rawIntensity = Math.min(
    1,
    (ratio - MIN_HIGHLIGHT_RATIO) / (1 - MIN_HIGHLIGHT_RATIO)
  );

  if (isBetter) {
    const alpha = 0.08 + 0.42 * Math.pow(rawIntensity, 0.85);
    return {
      polarity: "above",
      intensity: rawIntensity,
      style: {
        backgroundColor: `rgba(34, 197, 94, ${alpha.toFixed(3)})`,
        color: rawIntensity >= 0.45 ? "#0b361e" : "#143d24",
        fontWeight: rawIntensity >= 0.25 ? 600 : 500,
      },
    };
  }

  const alpha = 0.07 + 0.35 * Math.pow(rawIntensity, 0.85);
  return {
    polarity: "below",
    intensity: rawIntensity,
    style: {
      backgroundColor: `rgba(239, 68, 68, ${alpha.toFixed(3)})`,
      color: rawIntensity >= 0.45 ? "#5c1212" : "#6e1b1b",
      fontWeight: rawIntensity >= 0.25 ? 600 : 500,
    },
  };
}
