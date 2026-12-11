import { useCallback, useEffect, useMemo, useRef, useState } from "react";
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
  getDoubleheaderLabels,
  isSnapshotStale,
} from "./lib/format";
import {
  buildAppUrl,
  findTeamByAbbr,
  parseCurrentRoute,
  resolveDateChangeRoute,
  resolveSnapshotTarget,
  type AppRoute,
} from "./lib/routing";
import { Header, type ActiveTab } from "./components/Header";
import { StaleBanner } from "./components/StaleBanner";
import { HistoricalBanner } from "./components/HistoricalBanner";
import { StandingsTable } from "./components/StandingsTable";
import { UpcomingGames } from "./components/UpcomingGames";
import { TeamPage } from "./components/TeamPage";
import { MatchupPage } from "./components/MatchupPage";

const INDEX_REFRESH_MIN_INTERVAL_MS = 5 * 60 * 1000;

function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

function indexChanged(prev: SnapshotIndex | null, next: SnapshotIndex): boolean {
  if (!prev) return true;
  return (
    prev.latest_date !== next.latest_date ||
    prev.latest_revision !== next.latest_revision ||
    prev.dates.length !== next.dates.length
  );
}

function routeToTarget(route: AppRoute) {
  if (route.kind === "team") {
    return { kind: "team" as const, abbr: route.abbr };
  }
  if (route.kind === "game") {
    return { kind: "game" as const, gamePk: route.gamePk };
  }
  return { kind: "home" as const };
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
  const [matchupOrigin, setMatchupOrigin] = useState<
    | { kind: "team"; abbr: string; label: string }
    | { kind: "home"; tab: ActiveTab }
  >({ kind: "home", tab: "standings" });
  const [retryCount, setRetryCount] = useState(0);
  const [fallbackNotice, setFallbackNotice] = useState<{
    requestedDate: IsoDate;
    resolvedDate: IsoDate;
  } | null>(null);

  const [index, setIndex] = useState<SnapshotIndex | null>(null);
  const [indexLoading, setIndexLoading] = useState(true);
  const [indexError, setIndexError] = useState<string | null>(null);
  const lastIndexFetchAtRef = useRef<number>(0);

  const [standings, setStandings] = useState<StandingsSnapshot | null>(null);
  const [games, setGames] = useState<GamesSnapshot | null>(null);
  const [snapshotLoading, setSnapshotLoading] = useState(false);
  const [snapshotError, setSnapshotError] = useState<string | null>(null);

  useEffect(() => {
    const handlePopState = () => {
      setFallbackNotice(null);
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
        lastIndexFetchAtRef.current = Date.now();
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

  // Re-fetch snapshot index when a backgrounded tab becomes visible again (>= 5 min elapsed)
  // so tabs left open overnight pick up newly published daily runs automatically.
  useEffect(() => {
    let activeController: AbortController | null = null;

    const handleVisibilityChange = () => {
      if (document.visibilityState !== "visible") return;
      if (Date.now() - lastIndexFetchAtRef.current < INDEX_REFRESH_MIN_INTERVAL_MS) {
        return;
      }
      activeController?.abort();
      const controller = new AbortController();
      activeController = controller;

      fetchSnapshotIndex(controller.signal)
        .then((fresh) => {
          lastIndexFetchAtRef.current = Date.now();
          setIndex((prev) => (indexChanged(prev, fresh) ? fresh : prev));
        })
        .catch(() => {
          // Silent background refresh failure; keep existing state intact.
        });
    };

    document.addEventListener("visibilitychange", handleVisibilityChange);
    return () => {
      document.removeEventListener("visibilitychange", handleVisibilityChange);
      activeController?.abort();
    };
  }, []);

  const resolvedTarget = useMemo(
    () => resolveSnapshotTarget(index, route.requestedDate),
    [index, route.requestedDate]
  );

  // Normalize legacy /historical URLs and unresolved or latest ?date= params via replaceState
  // so browser history and shared links always reflect the canonical resolved snapshot date.
  useEffect(() => {
    const isLegacy = route.kind === "home" && Boolean(route.legacyHistorical);
    if (!isLegacy && !resolvedTarget.shouldNormalizeUrl) return;

    const target = routeToTarget(route);
    const canonicalPinned = index ? resolvedTarget.pinnedDate : route.requestedDate;
    const normalizedUrl = buildAppUrl(target, canonicalPinned);
    if (`${window.location.pathname}${window.location.search}` !== normalizedUrl) {
      window.history.replaceState(null, "", normalizedUrl);
    }

    if (resolvedTarget.fallbackFromDate && resolvedTarget.effectiveDate) {
      setFallbackNotice({
        requestedDate: resolvedTarget.fallbackFromDate,
        resolvedDate: resolvedTarget.effectiveDate,
      });
    }

    const nextRoute: AppRoute =
      route.kind === "team"
        ? { kind: "team", abbr: route.abbr, requestedDate: canonicalPinned }
        : route.kind === "game"
          ? { kind: "game", gamePk: route.gamePk, requestedDate: canonicalPinned }
          : { kind: "home", requestedDate: canonicalPinned };

    setRoute(nextRoute);
  }, [route, index, resolvedTarget]);

  // Preserve canonical ?date= across all in-app navigation whenever viewing a historical date.
  const pinnedDate: IsoDate | null = resolvedTarget.pinnedDate;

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
    const nextUrl = buildAppUrl(routeToTarget(nextRoute), nextRoute.requestedDate);
    if (`${window.location.pathname}${window.location.search}` !== nextUrl) {
      window.history.pushState(null, "", nextUrl);
    }
    setRoute(nextRoute);
    if (scrollTop) {
      window.scrollTo({ top: 0, behavior: "auto" });
    }
  }, []);

  const navigateHome = useCallback(() => {
    setFallbackNotice(null);
    pushRoute({ kind: "home", requestedDate: pinnedDate }, true);
  }, [pushRoute, pinnedDate]);

  const navigateTeam = useCallback(
    (abbr: string) => {
      setFallbackNotice(null);
      pushRoute(
        { kind: "team", abbr: abbr.toUpperCase(), requestedDate: pinnedDate },
        true
      );
    },
    [pushRoute, pinnedDate]
  );

  const navigateGame = useCallback(
    (gamePk: number) => {
      setFallbackNotice(null);
      if (route.kind === "team") {
        const originTeam = standings ? findTeamByAbbr(standings.teams, route.abbr) : null;
        setMatchupOrigin({
          kind: "team",
          abbr: originTeam?.abbr ?? route.abbr,
          label: originTeam ? `${originTeam.abbr} (${originTeam.name})` : route.abbr,
        });
      } else {
        setMatchupOrigin({ kind: "home", tab: activeTab });
      }
      pushRoute({ kind: "game", gamePk, requestedDate: pinnedDate }, true);
    },
    [route, standings, activeTab, pushRoute, pinnedDate]
  );

  const navigateDate = useCallback(
    (nextDate: IsoDate) => {
      setFallbackNotice(null);
      const nextRequested =
        index && nextDate === index.latest_date ? null : nextDate;
      const nextRoute = resolveDateChangeRoute(route, nextRequested);
      pushRoute(nextRoute, route.kind === "game");
    },
    [index, route, pushRoute]
  );

  const navigateReturnLatest = useCallback(() => {
    setFallbackNotice(null);
    const nextRoute = resolveDateChangeRoute(route, null);
    pushRoute(nextRoute, route.kind === "game");
  }, [route, pushRoute]);

  const handleRetry = useCallback(() => {
    setRetryCount((c) => c + 1);
  }, []);

  const homeUpcomingGames = useMemo(() => {
    if (!games) return [];
    return filterGamesWithinDays(games.games, games.as_of_date, HOME_UPCOMING_DAYS);
  }, [games]);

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

  const activeTeam = useMemo(() => {
    if (route.kind !== "team" || !standings) return null;
    return findTeamByAbbr(standings.teams, route.abbr);
  }, [route, standings]);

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
      document.title =
        resolvedTarget.isHistorical && resolvedTarget.effectiveDate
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

  const activeFallbackFromDate =
    fallbackNotice && fallbackNotice.resolvedDate === resolvedTarget.effectiveDate
      ? fallbackNotice.requestedDate
      : resolvedTarget.fallbackFromDate;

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
          allTeams={standings.teams}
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

      const backLabel =
        matchupOrigin.kind === "team"
          ? `Back to ${matchupOrigin.abbr}`
          : matchupOrigin.tab === "games"
            ? "Back to Upcoming Games"
            : "Back to Standings";
      const backUrl =
        matchupOrigin.kind === "team"
          ? buildTeamUrl(matchupOrigin.abbr)
          : buildHomeUrl();
      const handleGoBack = () => {
        if (matchupOrigin.kind === "team") {
          navigateTeam(matchupOrigin.abbr);
        } else {
          setActiveTab(matchupOrigin.tab);
          navigateHome();
        }
      };

      return (
        <MatchupPage
          game={activeGame}
          awayTeam={awayTeam}
          homeTeam={homeTeam}
          dhLabel={dhLabelsAll.get(activeGame.game_pk)}
          backLabel={backLabel}
          backUrl={backUrl}
          onGoBack={handleGoBack}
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

          {resolvedTarget.isHistorical && resolvedTarget.effectiveDate && (
            <HistoricalBanner
              selectedDate={resolvedTarget.effectiveDate}
              fallbackFromDate={activeFallbackFromDate}
              snapshotOrigin={standings?.snapshot_origin ?? null}
            />
          )}

          {!resolvedTarget.isHistorical &&
            activeFallbackFromDate &&
            resolvedTarget.effectiveDate && (
              <section
                id="latest-fallback-banner"
                className="banner banner--historical"
                role="status"
              >
                <div className="historical-info">
                  <span>
                    No snapshot exists for{" "}
                    <strong>{activeFallbackFromDate}</strong>. Showing the latest
                    available snapshot (
                    <strong>{resolvedTarget.effectiveDate}</strong>).
                  </span>
                </div>
                <button
                  type="button"
                  className="secondary-btn"
                  onClick={() => setFallbackNotice(null)}
                >
                  Dismiss
                </button>
              </section>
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
