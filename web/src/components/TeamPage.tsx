import { useMemo, useState } from "react";
import type { IsoDate, ScheduledGame, SeasonPhase, TeamStanding } from "../types";
import {
  TEAM_UPCOMING_DAYS,
  filterGamesWithinDays,
  formatExpectedRecord,
  formatPercent,
  formatRunDiff,
} from "../lib/format";
import { getStrengthRating } from "../lib/stats";
import { StatTables } from "./StatTables";
import { UpcomingGames } from "./UpcomingGames";

type TeamTab = "stats" | "games";

interface TeamPageProps {
  team: TeamStanding;
  allTeams: readonly TeamStanding[];
  allGames: readonly ScheduledGame[];
  asOfDate: IsoDate;
  seasonPhase: SeasonPhase;
  homeUrl: string;
  onGoHome: () => void;
  buildGameUrl: (gamePk: number) => string;
  onSelectGame: (gamePk: number) => void;
}

export function TeamPage({
  team,
  allTeams,
  allGames,
  asOfDate,
  seasonPhase,
  homeUrl,
  onGoHome,
  buildGameUrl,
  onSelectGame,
}: TeamPageProps) {
  const [activeTab, setActiveTab] = useState<TeamTab>("stats");

  const teamGames = useMemo(() => {
    const withinWindow = filterGamesWithinDays(allGames, asOfDate, TEAM_UPCOMING_DAYS);
    return withinWindow.filter(
      (g) => g.home_team_id === team.team_id || g.away_team_id === team.team_id
    );
  }, [allGames, asOfDate, team.team_id]);

  const strengthRating = getStrengthRating(team);
  const rdClass =
    team.run_diff > 0 ? "rd-pos" : team.run_diff < 0 ? "rd-neg" : "rd-zero";

  return (
    <section className="detail-page" aria-label={`${team.name} team overview`}>
      <nav className="breadcrumb-nav" aria-label="Breadcrumb">
        <a
          id="team-back-to-standings"
          href={homeUrl}
          className="back-link"
          onClick={(e) => {
            if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
            e.preventDefault();
            onGoHome();
          }}
        >
          ← Back to Standings
        </a>
      </nav>

      <header className="hero-card team-hero">
        <div className="team-hero-identity">
          <span className="team-hero-abbr">{team.abbr}</span>
          <div>
            <h2 className="team-hero-name">{team.name}</h2>
            <p className="team-hero-meta">
              {team.division} · {team.wins}–{team.losses} ·{" "}
              <span className={rdClass}>RD {formatRunDiff(team.run_diff)}</span>
            </p>
          </div>
        </div>

        <div className="team-hero-highlights">
          <div className="hero-kpi">
            <span className="hero-kpi-label">Strength</span>
            <span className="hero-kpi-value hero-kpi-value--accent tabular">
              {formatPercent(strengthRating)}
            </span>
          </div>
          <div className="hero-kpi">
            <span className="hero-kpi-label">Proj W–L</span>
            <span className="hero-kpi-value tabular">
              {formatExpectedRecord(team.proj_wins, team.proj_losses)}
            </span>
          </div>
          <div className="hero-kpi">
            <span className="hero-kpi-label">Playoff %</span>
            <span className="hero-kpi-value tabular">
              {formatPercent(team.playoff_prob)}
            </span>
          </div>
          <div className="hero-kpi">
            <span className="hero-kpi-label">WS %</span>
            <span className="hero-kpi-value tabular">
              {formatPercent(team.ws_prob)}
            </span>
          </div>
        </div>
      </header>

      <nav className="subpage-tabs" aria-label={`${team.abbr} sections`}>
        <button
          id="team-tab-stats"
          type="button"
          className={`nav-tab${activeTab === "stats" ? " nav-tab--active" : ""}`}
          aria-current={activeTab === "stats" ? "page" : undefined}
          onClick={() => setActiveTab("stats")}
        >
          Team Stats
        </button>
        <button
          id="team-tab-games"
          type="button"
          className={`nav-tab${activeTab === "games" ? " nav-tab--active" : ""}`}
          aria-current={activeTab === "games" ? "page" : undefined}
          onClick={() => setActiveTab("games")}
        >
          Upcoming Games
          <span className="nav-count tabular">{teamGames.length}</span>
        </button>
      </nav>

      {activeTab === "stats" ? (
        <StatTables mode="single" team={team} allTeams={allTeams} />
      ) : (
        <UpcomingGames
          games={teamGames}
          seasonPhase={seasonPhase}
          windowDays={TEAM_UPCOMING_DAYS}
          layout="team"
          highlightTeamId={team.team_id}
          buildGameUrl={buildGameUrl}
          onSelectGame={onSelectGame}
        />
      )}
    </section>
  );
}
