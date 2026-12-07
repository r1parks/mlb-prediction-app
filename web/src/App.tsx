import { useCallback, useEffect, useMemo, useState } from "react";
import type {
  GamesSnapshot,
  IsoDate,
  SnapshotIndex,
  StandingsSnapshot,
} from "./types";
import {
  fetchSnapshotForDate,
  fetchSnapshotIndex,
  getDataBaseUrl,
} from "./lib/api";
import { findNearestDate, isSnapshotStale } from "./lib/format";
import { Header, type ActiveTab } from "./components/Header";
import { StaleBanner } from "./components/StaleBanner";
import { HistoricalBanner } from "./components/HistoricalBanner";
import { StandingsTable } from "./components/StandingsTable";
import { UpcomingGames } from "./components/UpcomingGames";

type RouteMode = "live" | "historical";

interface RouteState {
  mode: RouteMode;
  requestedDate: IsoDate | null;
}

const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

function parseCurrentRoute(): RouteState {
  const pathname = window.location.pathname.replace(/\/+$/, "") || "/";
  if (pathname === "/historical") {
    const params = new URLSearchParams(window.location.search);
    const rawDate = params.get("date")?.trim() ?? "";
    return {
      mode: "historical",
      requestedDate: ISO_DATE_RE.test(rawDate) ? rawDate : null,
    };
  }
  return { mode: "live", requestedDate: null };
}

function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

function LoadingSkeleton() {
  return (
    <div className="table-card" aria-busy="true" aria-label="Loading projections">
      <div className="skeleton-rows">
        <div className="skeleton-line" style={{ width: "42%" }} />
        <div className="skeleton-line" style={{ width: "100%" }} />
        <div className="skeleton-line" style={{ width: "96%" }} />
        <div className="skeleton-line" style={{ width: "98%" }} />
        <div className="skeleton-line" style={{ width: "92%" }} />
        <div className="skeleton-line" style={{ width: "95%" }} />
        <div className="skeleton-line" style={{ width: "89%" }} />
      </div>
    </div>
  );
}

export function App() {
  const [route, setRoute] = useState<RouteState>(() => parseCurrentRoute());
  const [activeTab, setActiveTab] = useState<ActiveTab>("standings");
  const [retryCount, setRetryCount] = useState(0);

  const [index, setIndex] = useState<SnapshotIndex | null>(null);
  const [indexLoading, setIndexLoading] = useState(true);
  const [indexError, setIndexError] = useState<string | null>(null);

  const [standings, setStandings] = useState<StandingsSnapshot | null>(null);
  const [games, setGames] = useState<GamesSnapshot | null>(null);
  const [snapshotLoading, setSnapshotLoading] = useState(false);
  const [snapshotError, setSnapshotError] = useState<string | null>(null);

  useEffect(() => {
    const handlePopState = () => {
      setRoute(parseCurrentRoute());
    };
    window.addEventListener("popstate", handlePopState);
    return () => window.removeEventListener("popstate", handlePopState);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setIndexLoading(true);
    setIndexError(null);

    fetchSnapshotIndex(controller.signal)
      .then((data) => {
        setIndex(data);
        setIndexLoading(false);
      })
      .catch((err: unknown) => {
        if (isAbortError(err)) return;
        const message =
          err instanceof Error ? err.message : "Failed to load snapshot index.";
        setIndexError(message);
        setIndexLoading(false);
      });

    return () => controller.abort();
  }, [retryCount]);

  const resolvedTarget = useMemo(() => {
    if (!index) {
      return {
        effectiveDate: null as IsoDate | null,
        nearestDate: null as IsoDate | null,
        revision: undefined as string | undefined,
      };
    }

    if (route.mode === "live") {
      return {
        effectiveDate: index.latest_date,
        nearestDate: null,
        revision: index.latest_revision,
      };
    }

    const req = route.requestedDate;
    if (req === null) {
      return {
        effectiveDate: index.latest_date,
        nearestDate: null,
        revision: index.latest_revision,
      };
    }

    if (index.dates.includes(req)) {
      return {
        effectiveDate: req,
        nearestDate: null,
        revision: req === index.latest_date ? index.latest_revision : undefined,
      };
    }

    const nearest = findNearestDate(index.dates, req) ?? index.latest_date;
    return {
      effectiveDate: nearest,
      nearestDate: nearest,
      revision: nearest === index.latest_date ? index.latest_revision : undefined,
    };
  }, [index, route]);

  useEffect(() => {
    if (route.mode === "historical" && resolvedTarget.effectiveDate) {
      document.title = `MLB Predictions — Historical (${resolvedTarget.effectiveDate})`;
    } else {
      document.title = "MLB Predictions — Standings & Game Win Probabilities";
    }
  }, [route.mode, resolvedTarget.effectiveDate]);

  useEffect(() => {
    const targetDate = resolvedTarget.effectiveDate;
    if (!targetDate) return;

    const controller = new AbortController();
    setSnapshotLoading(true);
    setSnapshotError(null);

    fetchSnapshotForDate(targetDate, resolvedTarget.revision, controller.signal)
      .then((pair) => {
        setStandings(pair.standings);
        setGames(pair.games);
        setSnapshotLoading(false);
      })
      .catch((err: unknown) => {
        if (isAbortError(err)) return;
        const message =
          err instanceof Error
            ? err.message
            : `Failed to load snapshot for ${targetDate}.`;
        setSnapshotError(message);
        setSnapshotLoading(false);
      });

    return () => controller.abort();
  }, [resolvedTarget.effectiveDate, resolvedTarget.revision, retryCount]);

  const navigateToLive = useCallback(() => {
    if (window.location.pathname !== "/" || window.location.search !== "") {
      window.history.pushState(null, "", "/");
    }
    setRoute({ mode: "live", requestedDate: null });
  }, []);

  const navigateToHistoricalDate = useCallback((date: IsoDate) => {
    const nextUrl = `/historical?date=${encodeURIComponent(date)}`;
    if (`${window.location.pathname}${window.location.search}` !== nextUrl) {
      window.history.pushState(null, "", nextUrl);
    }
    setRoute({ mode: "historical", requestedDate: date });
  }, []);

  const handleRetry = useCallback(() => {
    setRetryCount((c) => c + 1);
  }, []);

  const isLoading = indexLoading || (snapshotLoading && !standings);
  const errorMessage = indexError ?? snapshotError;
  const showStaleBanner =
    route.mode === "live" &&
    standings !== null &&
    isSnapshotStale(standings.generated_at, standings.season_phase);

  const dataBaseUrl = getDataBaseUrl();

  return (
    <div className="app-shell">
      <Header
        standings={standings}
        gamesCount={games ? games.games.length : null}
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onGoHome={navigateToLive}
      />

      <main className="main-content">
        <div className="container">
          {showStaleBanner && standings && (
            <StaleBanner generatedAt={standings.generated_at} />
          )}

          {route.mode === "historical" &&
            index &&
            resolvedTarget.effectiveDate && (
              <HistoricalBanner
                availableDates={index.dates}
                selectedDate={resolvedTarget.effectiveDate}
                requestedDate={route.requestedDate}
                nearestDate={resolvedTarget.nearestDate}
                snapshotOrigin={standings?.snapshot_origin ?? null}
                onSelectDate={navigateToHistoricalDate}
                onReturnLive={navigateToLive}
              />
            )}

          {errorMessage ? (
            <section className="state-panel" role="alert">
              <h2>Unable to Load Projections</h2>
              <p>{errorMessage}</p>
              <p>
                Data origin: <code>{dataBaseUrl}</code>. For local development,
                serve your local snapshots with{" "}
                <code>
                  python3 scripts/serve_local_data.py --dir data --port 8000
                </code>
                .
              </p>
              <button
                id="retry-load-btn"
                type="button"
                className="secondary-btn"
                onClick={handleRetry}
              >
                Retry
              </button>
            </section>
          ) : isLoading ? (
            <LoadingSkeleton />
          ) : standings && games ? (
            <div style={snapshotLoading ? { opacity: 0.6, transition: "opacity 120ms ease" } : undefined}>
              {activeTab === "standings" ? (
                <StandingsTable teams={standings.teams} />
              ) : (
                <UpcomingGames
                  games={games.games}
                  seasonPhase={games.season_phase}
                />
              )}
            </div>
          ) : (
            <section className="state-panel">
              <h2>No Snapshots Available</h2>
              <p>
                The snapshot index at <code>{dataBaseUrl}</code> does not list
                any published dates yet.
              </p>
            </section>
          )}
        </div>
      </main>

      <footer className="site-footer">
        <div className="container footer-inner">
          <span>
            {standings ? (
              <>
                Model <strong>{standings.model_version}</strong> · Source:{" "}
                {standings.snapshot_origin === "live"
                  ? "Live daily run"
                  : "Historical backfill"}
              </>
            ) : (
              "MLB Predictions"
            )}
          </span>
          <span>
            Independent Elo &amp; Monte Carlo projections built from public MLB
            schedule data.
          </span>
        </div>
      </footer>
    </div>
  );
}

export default App;
