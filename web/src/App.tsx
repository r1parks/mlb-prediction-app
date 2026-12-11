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
import {
  HOME_UPCOMING_DAYS,
  filterGamesWithinDays,
  findNearestDate,
  getDoubleheaderLabels,
  isSnapshotStale,
} from "./lib/format";
import {
  buildAppUrl,
  parseCurrentRoute,
  type AppRoute,
} from "./lib/routing";
import { Header, type ActiveTab } from "./components/Header";
import { StaleBanner } from "./components/StaleBanner";
import { HistoricalBanner } from "./components/HistoricalBanner";
import { StandingsTable } from "./components/StandingsTable";
import { UpcomingGames } from "./components/UpcomingGames";
import { TeamPage } from "./components/TeamPage";
import { MatchupPage } from "./components/MatchupPage";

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
  const [route, setRoute] = useState<AppRoute>(() => parseCurrentRoute());
  const [activeTab, setActiveTab] = useState<ActiveTab>("standings");
  const [retryCount, setRetryCount] = useState(0);

  const [index, setIndex] = useState<SnapshotIndex | null>(null);
  const [indexLoading, setIndexLoading] = useState(true);
  const [indexError, setIndexError] = useState<string | null>(null);

  const [standings, setStandings] = useState<StandingsSnapshot | null>(null);
  const [games, setGames] = useState<GamesSnapshot | null>(null);
  const [snapshotLoading, setSnapshotLoading] = useState(false);
  const [snapshotError, setSnapshotError] = useState<string | null>(null);

  // Cleanly redirect legacy /historical?date=... URLs to universal /?date=...
  useEffect(() => {
    if (route.kind === "home" && route.legacyHistorical) {
      const normalizedUrl = buildAppUrl({ kind: "home" }, route.requestedDate);
      window.history.replaceState(null, "", normalizedUrl);
      setRoute({ kind: "home", requestedDate: route.requestedDate });
    }
  }, [route]);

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
        isHistorical: false,
      };
    }

    const req = route.requestedDate;
    if (req === null) {
      return {
        effectiveDate: index.latest_date,
        nearestDate: null,
        revision: index.latest_revision,
        isHistorical: false,
      };
    }

    if (index.dates.includes(req)) {
      return {
        effectiveDate: req,
        nearestDate: null,
        revision: req === index.latest_date ? index.latest_revision : undefined,
        isHistorical: req !== index.latest_date,
      };
    }

    const nearest = findNearestDate(index.dates, req) ?? index.latest_date;
    return {
      effectiveDate: nearest,
      nearestDate: nearest,
      revision: nearest === index.latest_date ? index.latest_revision : undefined,
      isHistorical: true,
    };
  }, [index, route.requestedDate]);

  // Preserve ?date= across all in-app navigation whenever viewing a pinned historical date.
  const pinnedDate: IsoDate | null = route.requestedDate;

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
        setStandings(null);
        setGames(null);
        setSnapshotError(message);
        setSnapshotLoading(false);
      });

    return () => controller.abort();
  }, [resolvedTarget.effectiveDate, resolvedTarget.revision, retryCount]);

  const pushRoute = useCallback((nextRoute: AppRoute, scrollTop: boolean) => {
    const target =
      nextRoute.kind === "home"
        ? ({ kind: "home" } as const)
        : nextRoute.kind === "team"
          ? ({ kind: "team", abbr: nextRoute.abbr } as const)
          : ({ kind: "game", gamePk: nextRoute.gamePk } as const);
    const nextUrl = buildAppUrl(target, nextRoute.requestedDate);
    if (`${window.location.pathname}${window.location.search}` !== nextUrl) {
      window.history.pushState(null, "", nextUrl);
    }
    setRoute(nextRoute);
    if (scrollTop) {
      window.scrollTo({ top: 0, behavior: "auto" });
    }
  }, []);

  const navigateHome = useCallback(() => {
    pushRoute({ kind: "home", requestedDate: pinnedDate }, true);
  }, [pushRoute, pinnedDate]);

  const navigateTeam = useCallback(
    (abbr: string) => {
      pushRoute(
        { kind: "team", abbr: abbr.toUpperCase(), requestedDate: pinnedDate },
        true
      );
    },
    [pushRoute, pinnedDate]
  );

  const navigateGame = useCallback(
    (gamePk: number) => {
      pushRoute({ kind: "game", gamePk, requestedDate: pinnedDate }, true);
    },
    [pushRoute, pinnedDate]
  );

  const navigateDate = useCallback(
    (nextDate: IsoDate) => {
      const nextRequested =
        index && nextDate === index.latest_date ? null : nextDate;
      if (route.kind === "team") {
        pushRoute(
          { kind: "team", abbr: route.abbr, requestedDate: nextRequested },
          false
        );
      } else if (route.kind === "game") {
        pushRoute(
          { kind: "game", gamePk: route.gamePk, requestedDate: nextRequested },
          false
        );
      } else {
        pushRoute({ kind: "home", requestedDate: nextRequested }, false);
      }
    },
    [index, route, pushRoute]
  );

  const navigateReturnLatest = useCallback(() => {
    if (route.kind === "team") {
      pushRoute({ kind: "team", abbr: route.abbr, requestedDate: null }, false);
    } else if (route.kind === "game") {
      pushRoute(
        { kind: "game", gamePk: route.gamePk, requestedDate: null },
        false
      );
    } else {
      pushRoute({ kind: "home", requestedDate: null }, false);
    }
  }, [route, pushRoute]);

  const handleRetry = useCallback(() => {
    setRetryCount((c) => c + 1);
  }, []);

  const homeUpcomingGames = useMemo(() => {
    if (!games) return [];
    return filterGamesWithinDays(games.games, games.as_of_date, HOME_UPCOMING_DAYS);
  }, [games]);

  const teamsByAbbr = useMemo(() => {
    const map = new Map<string, StandingsSnapshot["teams"][number]>();
    if (standings) {
      for (const t of standings.teams) {
        map.set(t.abbr.toUpperCase(), t);
      }
    }
    return map;
  }, [standings]);

  const teamsById = useMemo(() => {
    const map = new Map<number, StandingsSnapshot["teams"][number]>();
    if (standings) {
      for (const t of standings.teams) {
        map.set(t.team_id, t);
      }
    }
    return map;
  }, [standings]);

  const dhLabelsAll = useMemo(() => {
    return games ? getDoubleheaderLabels(games.games) : new Map<number, "G1" | "G2">();
  }, [games]);

  const activeTeam =
    route.kind === "team" ? teamsByAbbr.get(route.abbr.toUpperCase()) ?? null : null;

  const activeGame =
    route.kind === "game" && games
      ? games.games.find((g) => g.game_pk === route.gamePk) ?? null
      : null;

  // Dynamic per-page document title
  useEffect(() => {
    const dateSuffix =
      resolvedTarget.isHistorical && resolvedTarget.effectiveDate
        ? ` (${resolvedTarget.effectiveDate})`
        : "";
    if (route.kind === "team") {
      const label = activeTeam
        ? `${activeTeam.name} (${activeTeam.abbr})`
        : route.abbr;
      document.title = `${label} — MLB Predictions${dateSuffix}`;
    } else if (route.kind === "game") {
      const label = activeGame
        ? `${activeGame.away_abbr} @ ${activeGame.home_abbr}`
        : `Game #${route.gamePk}`;
      document.title = `${label} — MLB Predictions${dateSuffix}`;
    } else {
      document.title = resolvedTarget.isHistorical && resolvedTarget.effectiveDate
        ? `MLB Predictions — ${resolvedTarget.effectiveDate}`
        : "MLB Predictions — Standings & Game Win Probabilities";
    }
  }, [route, activeTeam, activeGame, resolvedTarget]);

  const buildHomeUrl = useCallback(
    () => buildAppUrl({ kind: "home" }, pinnedDate),
    [pinnedDate]
  );
  const buildTeamUrl = useCallback(
    (abbr: string) => buildAppUrl({ kind: "team", abbr }, pinnedDate),
    [pinnedDate]
  );
  const buildGameUrl = useCallback(
    (gamePk: number) => buildAppUrl({ kind: "game", gamePk }, pinnedDate),
    [pinnedDate]
  );

  const isLoading = indexLoading || (snapshotLoading && !standings);
  const errorMessage = indexError ?? snapshotError;
  const showStaleBanner =
    !resolvedTarget.isHistorical &&
    standings !== null &&
    isSnapshotStale(standings.generated_at, standings.season_phase);

  const dataBaseUrl = getDataBaseUrl();

  const renderMainView = () => {
    if (!standings || !games) return null;

    if (route.kind === "team") {
      if (!activeTeam) {
        return (
          <section className="state-panel">
            <h2>Team Not Found</h2>
            <p>
              No MLB club with abbreviation <strong>{route.abbr}</strong> exists
              in the {standings.season} snapshot.
            </p>
            <button
              type="button"
              className="secondary-btn"
              onClick={navigateHome}
            >
              Back to Standings
            </button>
          </section>
        );
      }

      return (
        <TeamPage
          key={activeTeam.team_id}
          team={activeTeam}
          allGames={games.games}
          asOfDate={games.as_of_date}
          seasonPhase={games.season_phase}
          homeUrl={buildHomeUrl()}
          onGoHome={navigateHome}
          buildGameUrl={buildGameUrl}
          onSelectGame={navigateGame}
        />
      );
    }

    if (route.kind === "game") {
      const awayTeam = activeGame
        ? teamsById.get(activeGame.away_team_id) ?? null
        : null;
      const homeTeam = activeGame
        ? teamsById.get(activeGame.home_team_id) ?? null
        : null;

      if (!activeGame || !awayTeam || !homeTeam) {
        return (
          <section className="state-panel">
            <h2>Matchup Not in Upcoming Schedule</h2>
            <p>
              Game <strong>#{route.gamePk}</strong> is not within the 14-day
              upcoming schedule as of{" "}
              <strong>{games.as_of_date}</strong> (it may already be final or
              scheduled later in the season).
            </p>
            <button
              type="button"
              className="secondary-btn"
              onClick={navigateHome}
            >
              Back to Standings
            </button>
          </section>
        );
      }

      return (
        <MatchupPage
          game={activeGame}
          awayTeam={awayTeam}
          homeTeam={homeTeam}
          dhLabel={dhLabelsAll.get(activeGame.game_pk)}
          homeUrl={buildHomeUrl()}
          onGoHome={navigateHome}
          buildTeamUrl={buildTeamUrl}
          onSelectTeam={navigateTeam}
        />
      );
    }

    return activeTab === "standings" ? (
      <StandingsTable
        teams={standings.teams}
        buildTeamUrl={buildTeamUrl}
        onSelectTeam={navigateTeam}
      />
    ) : (
      <UpcomingGames
        games={homeUpcomingGames}
        seasonPhase={games.season_phase}
        windowDays={HOME_UPCOMING_DAYS}
        buildGameUrl={buildGameUrl}
        onSelectGame={navigateGame}
      />
    );
  };

  return (
    <div className="app-shell">
      <Header
        standings={standings}
        gamesCount={games ? homeUpcomingGames.length : null}
        showPrimaryTabs={route.kind === "home"}
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        homeUrl={buildHomeUrl()}
        onGoHome={navigateHome}
        availableDates={index ? index.dates : []}
        selectedDate={resolvedTarget.effectiveDate}
        isHistorical={resolvedTarget.isHistorical}
        onSelectDate={navigateDate}
        onReturnLatest={navigateReturnLatest}
      />

      <main className="main-content">
        <div className="container">
          {showStaleBanner && standings && (
            <StaleBanner generatedAt={standings.generated_at} />
          )}

          {resolvedTarget.isHistorical &&
            index &&
            resolvedTarget.effectiveDate && (
              <HistoricalBanner
                availableDates={index.dates}
                selectedDate={resolvedTarget.effectiveDate}
                requestedDate={route.requestedDate}
                nearestDate={resolvedTarget.nearestDate}
                snapshotOrigin={standings?.snapshot_origin ?? null}
                onSelectDate={navigateDate}
                onReturnLive={navigateReturnLatest}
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
            <div
              style={
                snapshotLoading
                  ? { opacity: 0.6, transition: "opacity 120ms ease" }
                  : undefined
              }
            >
              {renderMainView()}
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
            Independent ensemble &amp; Monte Carlo projections built from public
            MLB schedule and boxscore data.
          </span>
        </div>
      </footer>
    </div>
  );
}

export default App;
