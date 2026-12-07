import type { StandingsSnapshot } from "../types";
import { formatGeneratedAt, formatIsoDateShort, formatPhaseLabel } from "../lib/format";

export type ActiveTab = "standings" | "games";

interface HeaderProps {
  standings: StandingsSnapshot | null;
  gamesCount: number | null;
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  onGoHome: () => void;
}

export function Header({
  standings,
  gamesCount,
  activeTab,
  onSelectTab,
  onGoHome,
}: HeaderProps) {
  const phaseModifier = standings
    ? `phase-badge phase-badge--${standings.season_phase}`
    : "phase-badge";

  return (
    <header className="site-header">
      <div className="container">
        <div className="header-top">
          <div className="brand-block">
            <h1 className="site-title">
              <a
                href="/"
                className="site-title-link"
                onClick={(e) => {
                  e.preventDefault();
                  onGoHome();
                }}
              >
                MLB Predictions
              </a>
            </h1>
            <p className="site-subtitle">
              Daily team standings projections &amp; 7-day game win probabilities
            </p>
          </div>

          {standings && (
            <div className="meta-strip" aria-label="Snapshot metadata">
              <span className={phaseModifier}>
                {standings.season} {formatPhaseLabel(standings.season_phase)}
              </span>
              <span className="meta-item tabular">
                <span className="meta-label">As of</span>
                <strong>{formatIsoDateShort(standings.as_of_date)}</strong>
              </span>
              <span className="meta-item tabular">
                <span className="meta-label">Updated</span>
                <span>{formatGeneratedAt(standings.generated_at)}</span>
              </span>
            </div>
          )}
        </div>

        <nav className="primary-nav" aria-label="Primary views">
          <button
            id="nav-tab-standings"
            type="button"
            className={`nav-tab${activeTab === "standings" ? " nav-tab--active" : ""}`}
            aria-current={activeTab === "standings" ? "page" : undefined}
            onClick={() => onSelectTab("standings")}
          >
            Standings
          </button>
          <button
            id="nav-tab-games"
            type="button"
            className={`nav-tab${activeTab === "games" ? " nav-tab--active" : ""}`}
            aria-current={activeTab === "games" ? "page" : undefined}
            onClick={() => onSelectTab("games")}
          >
            Upcoming Games
            {gamesCount !== null && (
              <span className="nav-count tabular">{gamesCount}</span>
            )}
          </button>
        </nav>
      </div>
    </header>
  );
}
