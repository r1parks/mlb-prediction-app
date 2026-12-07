import type {
  GamesSnapshot,
  IsoDate,
  SnapshotIndex,
  StandingsSnapshot,
} from "../types";

export const DEFAULT_DATA_BASE_URL = "https://mlb-data.bobparks.info";

export function getDataBaseUrl(): string {
  const raw = import.meta.env.VITE_DATA_BASE_URL?.trim();
  const base = raw && raw.length > 0 ? raw : DEFAULT_DATA_BASE_URL;
  return base.replace(/\/+$/, "");
}

async function fetchJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} fetching ${url}`);
  }
  return (await response.json()) as T;
}

export async function fetchSnapshotIndex(signal?: AbortSignal): Promise<SnapshotIndex> {
  const baseUrl = getDataBaseUrl();
  return fetchJson<SnapshotIndex>(`${baseUrl}/snapshots/index.json`, signal);
}

export interface SnapshotPair {
  standings: StandingsSnapshot;
  games: GamesSnapshot;
}

export async function fetchSnapshotForDate(
  date: IsoDate,
  revision?: string,
  signal?: AbortSignal
): Promise<SnapshotPair> {
  const baseUrl = getDataBaseUrl();
  const query = revision ? `?v=${encodeURIComponent(revision)}` : "";
  const [standings, games] = await Promise.all([
    fetchJson<StandingsSnapshot>(`${baseUrl}/snapshots/${date}/standings.json${query}`, signal),
    fetchJson<GamesSnapshot>(`${baseUrl}/snapshots/${date}/games.json${query}`, signal),
  ]);
  return { standings, games };
}
