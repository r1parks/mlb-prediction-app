import type { IsoDate, ScheduledGame, SeasonPhase } from "../types";

export const STALE_THRESHOLD_MS = 36 * 60 * 60 * 1000;
export const HOME_UPCOMING_DAYS = 7;
export const TEAM_UPCOMING_DAYS = 14;
export const DASH = "—";

export function formatPhaseLabel(phase: SeasonPhase): string {
  switch (phase) {
    case "preseason":
      return "Preseason";
    case "regular_season":
      return "Regular Season";
    case "postseason":
      return "Postseason";
    case "offseason":
      return "Offseason";
  }
}

const MULTI_WORD_NICKNAMES: readonly string[] = [
  "Red Sox",
  "White Sox",
  "Blue Jays",
];

/**
 * Extract a short, fan-friendly team nickname for compact mobile layouts
 * (e.g. "Los Angeles Dodgers" -> "Dodgers", "Boston Red Sox" -> "Red Sox",
 * "Athletics" -> "Athletics").
 */
export function getTeamNickname(fullName: string): string {
  const trimmed = fullName.trim();
  if (!trimmed) return "";
  for (const multi of MULTI_WORD_NICKNAMES) {
    if (trimmed.endsWith(multi)) return multi;
  }
  const parts = trimmed.split(/\s+/);
  return parts[parts.length - 1] ?? trimmed;
}

export function formatPercent(prob: number | null | undefined): string {
  if (prob === null || prob === undefined || !Number.isFinite(prob)) return DASH;
  return `${(prob * 100).toFixed(1)}%`;
}

export function formatSignedPercent(ratio: number | null | undefined): string {
  if (ratio === null || ratio === undefined || !Number.isFinite(ratio)) return DASH;
  const pct = ratio * 100;
  if (pct < 0) return `−${Math.abs(pct).toFixed(1)}%`;
  return `${pct.toFixed(1)}%`;
}

export function formatWinPct(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return DASH;
  if (val >= 1) return "1.000";
  if (val <= 0) return ".000";
  return val.toFixed(3).replace(/^0/, "");
}

export function formatWoba(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return DASH;
  if (val >= 1) return val.toFixed(3);
  return val.toFixed(3).replace(/^0/, "");
}

export function formatPerGame(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return DASH;
  return val.toFixed(2);
}

export function formatSignedPerGame(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return DASH;
  if (val > 0.004) return `+${val.toFixed(2)}`;
  if (val < -0.004) return `−${Math.abs(val).toFixed(2)}`;
  return "0.00";
}

export function formatFip(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return DASH;
  return val.toFixed(2);
}

export function formatExpectedRecord(projWins: number, projLosses: number): string {
  return `${projWins.toFixed(1)}–${projLosses.toFixed(1)}`;
}

export function formatRunDiff(runDiff: number): string {
  if (runDiff > 0) return `+${runDiff}`;
  if (runDiff < 0) return `−${Math.abs(runDiff)}`;
  return "0";
}

export function addDaysIso(isoDate: IsoDate, deltaDays: number): IsoDate {
  const parts = isoDate.split("-").map(Number);
  if (parts.length !== 3 || parts.some(Number.isNaN)) return isoDate;
  const dt = new Date(Date.UTC(parts[0], parts[1] - 1, parts[2] + deltaDays));
  const y = dt.getUTCFullYear();
  const m = String(dt.getUTCMonth() + 1).padStart(2, "0");
  const d = String(dt.getUTCDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

/**
 * Filter upcoming games to [asOfDate, asOfDate + windowDays - 1].
 */
export function filterGamesWithinDays(
  games: readonly ScheduledGame[],
  asOfDate: IsoDate,
  windowDays: number
): ScheduledGame[] {
  const endDate = addDaysIso(asOfDate, Math.max(1, windowDays) - 1);
  return games.filter((g) => g.date >= asOfDate && g.date <= endDate);
}

export function isSnapshotStale(
  generatedAt: string,
  seasonPhase: SeasonPhase,
  nowMs: number = Date.now()
): boolean {
  if (seasonPhase === "offseason") return false;
  const parsed = Date.parse(generatedAt);
  if (Number.isNaN(parsed)) return false;
  return nowMs - parsed > STALE_THRESHOLD_MS;
}

export function formatGeneratedAt(isoDateTime: string): string {
  const dt = new Date(isoDateTime);
  if (Number.isNaN(dt.getTime())) return isoDateTime;
  return new Intl.DateTimeFormat(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "numeric",
    minute: "2-digit",
    timeZoneName: "short",
  }).format(dt);
}

export function formatIsoDateLong(isoDate: IsoDate): string {
  const parts = isoDate.split("-").map(Number);
  if (parts.length !== 3 || parts.some(Number.isNaN)) return isoDate;
  const utcDate = new Date(Date.UTC(parts[0], parts[1] - 1, parts[2], 12, 0, 0));
  return new Intl.DateTimeFormat(undefined, {
    weekday: "long",
    month: "long",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  }).format(utcDate);
}

export function formatIsoDateShort(isoDate: IsoDate): string {
  const parts = isoDate.split("-").map(Number);
  if (parts.length !== 3 || parts.some(Number.isNaN)) return isoDate;
  const utcDate = new Date(Date.UTC(parts[0], parts[1] - 1, parts[2], 12, 0, 0));
  return new Intl.DateTimeFormat(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  }).format(utcDate);
}

export function formatLocalStartTime(game: ScheduledGame): string {
  if (game.start_time_tbd) return "TBD";
  const dt = new Date(game.game_datetime);
  if (Number.isNaN(dt.getTime())) return "TBD";
  return new Intl.DateTimeFormat(undefined, {
    hour: "numeric",
    minute: "2-digit",
    timeZoneName: "short",
  }).format(dt);
}

/**
 * Determine which game_pks belong to a doubleheader on the same date so both
 * G1 and G2 display clean doubleheader indicators.
 */
export function getDoubleheaderLabels(games: readonly ScheduledGame[]): Map<number, "G1" | "G2"> {
  const matchupDateCounts = new Map<string, number>();
  for (const g of games) {
    const key = `${g.date}|${g.away_team_id}|${g.home_team_id}`;
    matchupDateCounts.set(key, (matchupDateCounts.get(key) ?? 0) + 1);
  }

  const labels = new Map<number, "G1" | "G2">();
  for (const g of games) {
    const key = `${g.date}|${g.away_team_id}|${g.home_team_id}`;
    const isDh = g.game_number === 2 || (matchupDateCounts.get(key) ?? 0) > 1;
    if (isDh) {
      labels.set(g.game_pk, g.game_number === 2 ? "G2" : "G1");
    }
  }
  return labels;
}

/**
 * Find the closest available date in a sorted dates array to `target`.
 */
export function findNearestDate(dates: readonly IsoDate[], target: IsoDate): IsoDate | null {
  if (dates.length === 0) return null;
  if (target <= dates[0]) return dates[0];
  if (target >= dates[dates.length - 1]) return dates[dates.length - 1];

  const targetMs = Date.parse(`${target}T12:00:00Z`);
  let best = dates[0];
  let bestDist = Infinity;
  for (const d of dates) {
    const dist = Math.abs(Date.parse(`${d}T12:00:00Z`) - targetMs);
    if (dist < bestDist) {
      bestDist = dist;
      best = d;
    }
  }
  return best;
}
