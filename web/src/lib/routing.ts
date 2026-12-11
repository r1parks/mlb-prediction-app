import type { IsoDate } from "../types";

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
