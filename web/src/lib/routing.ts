import type { IsoDate, SnapshotIndex, TeamStanding } from "../types";
import { findNearestDate } from "./format";

export const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

export type AppRoute =
  | {
      kind: "home";
      requestedDate: IsoDate | null;
      legacyHistorical?: boolean;
    }
  | {
      kind: "team";
      abbr: string;
      requestedDate: IsoDate | null;
    }
  | {
      kind: "game";
      gamePk: number;
      requestedDate: IsoDate | null;
    };

export interface ResolvedSnapshotTarget {
  effectiveDate: IsoDate | null;
  /** Canonical date to keep in `?date=`, or `null` when viewing the latest snapshot. */
  pinnedDate: IsoDate | null;
  revision: string | undefined;
  isHistorical: boolean;
  /** Non-null when `requestedDate` did not exist in the index and snapped to `effectiveDate`. */
  fallbackFromDate: IsoDate | null;
  /** True when the browser URL should be normalized via `replaceState` to match `pinnedDate`. */
  shouldNormalizeUrl: boolean;
}

/**
 * Bidirectional franchise abbreviation aliases so cross-season URLs (e.g. Athletics
 * OAK -> ATH in 2025) and common MLB shorthand still resolve cleanly across dates.
 */
export const TEAM_ABBR_ALIASES: Readonly<Record<string, readonly string[]>> = {
  ATH: ["OAK"],
  OAK: ["ATH"],
  AZ: ["ARI"],
  ARI: ["AZ"],
  CHW: ["CWS"],
  CWS: ["CHW"],
  KC: ["KCR"],
  KCR: ["KC"],
  SD: ["SDP"],
  SDP: ["SD"],
  SF: ["SFG"],
  SFG: ["SF"],
  TB: ["TBR"],
  TBR: ["TB"],
  WAS: ["WSH"],
  WSH: ["WAS"],
};

export function parseDateParam(search: string): IsoDate | null {
  const params = new URLSearchParams(search);
  const raw = params.get("date")?.trim() ?? "";
  return ISO_DATE_RE.test(raw) ? raw : null;
}

export function parseRoute(pathname: string, search: string): AppRoute {
  const cleanPath = pathname.replace(/\/+$/, "") || "/";
  const requestedDate = parseDateParam(search);

  if (cleanPath === "/historical") {
    return {
      kind: "home",
      requestedDate,
      legacyHistorical: true,
    };
  }

  const teamMatch = cleanPath.match(/^\/team\/([a-zA-Z]{2,4})$/);
  if (teamMatch) {
    return {
      kind: "team",
      abbr: teamMatch[1].toUpperCase(),
      requestedDate,
    };
  }

  const gameMatch = cleanPath.match(/^\/game\/(\d+)$/);
  if (gameMatch) {
    const pk = Number(gameMatch[1]);
    if (Number.isSafeInteger(pk) && pk > 0) {
      return {
        kind: "game",
        gamePk: pk,
        requestedDate,
      };
    }
  }

  return {
    kind: "home",
    requestedDate,
  };
}

export function parseCurrentRoute(): AppRoute {
  return parseRoute(window.location.pathname, window.location.search);
}

export function buildAppUrl(
  target:
    | { kind: "home" }
    | { kind: "team"; abbr: string }
    | { kind: "game"; gamePk: number },
  pinnedDate: IsoDate | null
): string {
  let basePath = "/";
  if (target.kind === "team") {
    basePath = `/team/${encodeURIComponent(target.abbr.toUpperCase())}`;
  } else if (target.kind === "game") {
    basePath = `/game/${target.gamePk}`;
  }

  if (pinnedDate) {
    return `${basePath}?date=${encodeURIComponent(pinnedDate)}`;
  }
  return basePath;
}

/**
 * Pure snapshot date resolution against the published index.
 *
 * Ensures that:
 * - Missing dates resolving to `latest_date` are treated as latest (`isHistorical: false`,
 *   `pinnedDate: null`) rather than an inconsistent historical state.
 * - Explicit `?date=<latest>` or missing dates signal `shouldNormalizeUrl: true` so the
 *   caller can normalize the URL via `replaceState` and carry a valid `pinnedDate`.
 */
export function resolveSnapshotTarget(
  index: SnapshotIndex | null,
  requestedDate: IsoDate | null
): ResolvedSnapshotTarget {
  if (!index || index.dates.length === 0) {
    return {
      effectiveDate: null,
      pinnedDate: null,
      revision: undefined,
      isHistorical: false,
      fallbackFromDate: null,
      shouldNormalizeUrl: false,
    };
  }

  if (requestedDate === null) {
    return {
      effectiveDate: index.latest_date,
      pinnedDate: null,
      revision: index.latest_revision,
      isHistorical: false,
      fallbackFromDate: null,
      shouldNormalizeUrl: false,
    };
  }

  if (requestedDate === index.latest_date) {
    return {
      effectiveDate: index.latest_date,
      pinnedDate: null,
      revision: index.latest_revision,
      isHistorical: false,
      fallbackFromDate: null,
      shouldNormalizeUrl: true,
    };
  }

  if (index.dates.includes(requestedDate)) {
    return {
      effectiveDate: requestedDate,
      pinnedDate: requestedDate,
      revision: undefined,
      isHistorical: true,
      fallbackFromDate: null,
      shouldNormalizeUrl: false,
    };
  }

  const nearest = findNearestDate(index.dates, requestedDate) ?? index.latest_date;
  const resolvedIsLatest = nearest === index.latest_date;
  return {
    effectiveDate: nearest,
    pinnedDate: resolvedIsLatest ? null : nearest,
    revision: resolvedIsLatest ? index.latest_revision : undefined,
    isHistorical: !resolvedIsLatest,
    fallbackFromDate: requestedDate,
    shouldNormalizeUrl: true,
  };
}

/**
 * Determine the next route when the user changes the date from the global header picker.
 *
 * Home and Team routes always exist across dates, whereas a specific Matchup `/game/:pk`
 * only lives in `games.json` for its 14-day pre-game window — so changing the date from a
 * Matchup page cleanly returns to Standings (`/`) for the newly selected date instead of
 * stranding the user on "Matchup Not in Upcoming Schedule".
 */
export function resolveDateChangeRoute(
  currentRoute: AppRoute,
  nextRequestedDate: IsoDate | null
): AppRoute {
  if (currentRoute.kind === "team") {
    return {
      kind: "team",
      abbr: currentRoute.abbr,
      requestedDate: nextRequestedDate,
    };
  }
  return {
    kind: "home",
    requestedDate: nextRequestedDate,
  };
}

/**
 * Validate a typed/selected `<input type="date">` value before committing navigation.
 * Rejects empty strings, malformed values, and partial typed years like `0002-07-01`
 * that fall outside `[minDate, maxDate]`.
 */
export function isDateInputInBounds(
  value: string,
  minDate: IsoDate | undefined,
  maxDate: IsoDate | undefined
): value is IsoDate {
  if (!ISO_DATE_RE.test(value)) return false;
  if (minDate && value < minDate) return false;
  if (maxDate && value > maxDate) return false;
  return true;
}

/**
 * Resolve a team standing by URL abbreviation, with franchise alias fallback (e.g. ATH <-> OAK).
 */
export function findTeamByAbbr(
  teams: readonly TeamStanding[],
  abbr: string
): TeamStanding | null {
  const normalized = abbr.trim().toUpperCase();
  if (!normalized) return null;

  const exact = teams.find((t) => t.abbr.toUpperCase() === normalized);
  if (exact) return exact;

  const aliases = TEAM_ABBR_ALIASES[normalized];
  if (!aliases) return null;
  for (const alias of aliases) {
    const match = teams.find((t) => t.abbr.toUpperCase() === alias);
    if (match) return match;
  }
  return null;
}
