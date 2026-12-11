import type { ScheduledGame, TeamStanding } from "../types";
import {
  formatIsoDateLong,
  formatLocalStartTime,
  formatPercent,
} from "../lib/format";
import { StatTables } from "./StatTables";

interface MatchupPageProps {
  game: ScheduledGame;
  awayTeam: TeamStanding;
  homeTeam: TeamStanding;
  dhLabel?: "G1" | "G2";
  homeUrl: string;
  onGoHome: () => void;
  buildTeamUrl: (abbr: string) => string;
  onSelectTeam: (abbr: string) => void;
}

export function MatchupPage({
  game,
  awayTeam,
  homeTeam,
  dhLabel,
  homeUrl,
  onGoHome,
  buildTeamUrl,
  onSelectTeam,
}: MatchupPageProps) {
  const homeProb = game.home_win_prob;
  const awayProb = 1 - homeProb;
  const awayFav = awayProb > 0.5;
  const homeFav = homeProb >= 0.5;
  const awayWidth = Math.max(2, Math.min(98, awayProb * 100));
  const homeWidth = 100 - awayWidth;

  const handleLinkClick = (
    e: React.MouseEvent<HTMLAnchorElement>,
    action: () => void
  ) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
    e.preventDefault();
    action();
  };

  return (
    <section
      className="detail-page"
      aria-label={`${awayTeam.name} at ${homeTeam.name} matchup`}
    >
      <nav className="breadcrumb-nav" aria-label="Breadcrumb">
        <a
          id="matchup-back-to-standings"
          href={homeUrl}
          className="back-link"
          onClick={(e) => handleLinkClick(e, onGoHome)}
        >
          ← Back to Standings
        </a>
      </nav>

      <header className="hero-card matchup-hero">
        <div className="matchup-hero-top">
          <span className="matchup-hero-date">
            {formatIsoDateLong(game.date)} ·{" "}
            <span className="tabular">{formatLocalStartTime(game)}</span>
          </span>
          {dhLabel && (
            <span className="dh-badge">
              Doubleheader {dhLabel}
            </span>
          )}
        </div>

        <div className="matchup-hero-teams">
          <div className="matchup-hero-side matchup-hero-side--away">
            <span className="matchup-role-tag">Away</span>
            <a
              id={`matchup-away-team-${awayTeam.abbr.toLowerCase()}`}
              href={buildTeamUrl(awayTeam.abbr)}
              className="matchup-team-link"
              onClick={(e) => handleLinkClick(e, () => onSelectTeam(awayTeam.abbr))}
            >
              <span className="matchup-team-abbr">{awayTeam.abbr}</span>
              <span className="matchup-team-name">{awayTeam.name}</span>
            </a>
            <span className="matchup-team-record tabular">
              {awayTeam.wins}–{awayTeam.losses} · {awayTeam.division}
            </span>
            <span
              className={`matchup-hero-prob tabular${awayFav ? " matchup-hero-prob--fav" : ""}`}
            >
              {formatPercent(awayProb)}
            </span>
          </div>

          <div className="matchup-hero-vs" aria-hidden="true">
            @
          </div>

          <div className="matchup-hero-side matchup-hero-side--home">
            <span className="matchup-role-tag">Home</span>
            <a
              id={`matchup-home-team-${homeTeam.abbr.toLowerCase()}`}
              href={buildTeamUrl(homeTeam.abbr)}
              className="matchup-team-link"
              onClick={(e) => handleLinkClick(e, () => onSelectTeam(homeTeam.abbr))}
            >
              <span className="matchup-team-abbr">{homeTeam.abbr}</span>
              <span className="matchup-team-name">{homeTeam.name}</span>
            </a>
            <span className="matchup-team-record tabular">
              {homeTeam.wins}–{homeTeam.losses} · {homeTeam.division}
            </span>
            <span
              className={`matchup-hero-prob tabular${homeFav ? " matchup-hero-prob--fav" : ""}`}
            >
              {formatPercent(homeProb)}
            </span>
          </div>
        </div>

        <div
          className="split-bar split-bar--lg"
          role="img"
          aria-label={`${awayTeam.abbr} ${formatPercent(awayProb)} at ${homeTeam.abbr} ${formatPercent(homeProb)}`}
        >
          <div
            className={`split-bar-away${awayFav ? " split-bar-away--fav" : ""}`}
            style={{ width: `${awayWidth}%` }}
          />
          <div
            className={`split-bar-home${homeFav ? " split-bar-home--fav" : ""}`}
            style={{ width: `${homeWidth}%` }}
          />
          <span className="split-bar-mid" aria-hidden="true" />
        </div>
      </header>

      <StatTables mode="matchup" awayTeam={awayTeam} homeTeam={homeTeam} />
    </section>
  );
}
