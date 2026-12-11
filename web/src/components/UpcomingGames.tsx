import { useMemo } from "react";
import type { IsoDate, ScheduledGame, SeasonPhase } from "../types";
import {
  formatIsoDateLong,
  formatIsoDateShort,
  formatLocalStartTime,
  formatPercent,
  getDoubleheaderLabels,
} from "../lib/format";

interface UpcomingGamesProps {
  games: readonly ScheduledGame[];
  seasonPhase: SeasonPhase;
  windowDays: number;
  layout?: "league" | "team";
  highlightTeamId?: number;
  buildGameUrl: (gamePk: number) => string;
  onSelectGame: (gamePk: number) => void;
}

export function UpcomingGames({
  games,
  seasonPhase,
  windowDays,
  layout = "league",
  highlightTeamId,
  buildGameUrl,
  onSelectGame,
}: UpcomingGamesProps) {
  const { sortedGames, groupedDates, dhLabels } = useMemo(() => {
    const sorted = [...games].sort(
      (a, b) =>
        a.date.localeCompare(b.date) ||
        a.game_datetime.localeCompare(b.game_datetime) ||
        a.game_number - b.game_number ||
        a.game_pk - b.game_pk
    );

    const groups = new Map<IsoDate, ScheduledGame[]>();
    for (const game of sorted) {
      const list = groups.get(game.date);
      if (list) {
        list.push(game);
      } else {
        groups.set(game.date, [game]);
      }
    }

    return {
      sortedGames: sorted,
      groupedDates: Array.from(groups.entries()),
      dhLabels: getDoubleheaderLabels(sorted),
    };
  }, [games]);

  if (sortedGames.length === 0) {
    return (
      <section className="state-panel" aria-label="No upcoming games">
        <h2>No Upcoming Games Scheduled</h2>
        <p>
          {seasonPhase === "offseason"
            ? "The season has concluded. Upcoming game win probabilities will return 14 days before Opening Day."
            : seasonPhase === "postseason"
              ? `No resolved postseason matchups are scheduled in the next ${windowDays} days while active series conclude.`
              : `There are no scheduled games within the next ${windowDays} days.`}
        </p>
      </section>
    );
  }

  const renderGameCard = (game: ScheduledGame, showDateInCard: boolean) => {
    const homeProb = game.home_win_prob;
    const awayProb = 1 - homeProb;
    const homeFav = homeProb >= 0.5;
    const awayFav = awayProb > 0.5;
    const dhLabel = dhLabels.get(game.game_pk);
    const awayWidth = Math.max(2, Math.min(98, awayProb * 100));
    const homeWidth = 100 - awayWidth;
    const awayFocused = highlightTeamId === game.away_team_id;
    const homeFocused = highlightTeamId === game.home_team_id;

    return (
      <a
        key={game.game_pk}
        id={`game-card-${game.game_pk}`}
        href={buildGameUrl(game.game_pk)}
        className="game-card game-card--link"
        onClick={(e) => {
          if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) {
            return;
          }
          e.preventDefault();
          onSelectGame(game.game_pk);
        }}
      >
        <div className="game-meta">
          <span className="game-time tabular">
            {showDateInCard ? (
              <>
                <strong className="game-date-inline">{formatIsoDateShort(game.date)}</strong>
                {" · "}
                {formatLocalStartTime(game)}
              </>
            ) : (
              formatLocalStartTime(game)
            )}
          </span>
          <div className="game-meta-right">
            {dhLabel && (
              <span
                className="dh-badge"
                title={`Doubleheader Game ${dhLabel === "G2" ? 2 : 1}`}
              >
                {dhLabel}
              </span>
            )}
            <span className="game-card-cta" aria-hidden="true">
              Matchup →
            </span>
          </div>
        </div>

        <div className="matchup-row">
          <div
            className={`matchup-side matchup-side--away${awayFav ? " matchup-side--favorite" : ""}${awayFocused ? " matchup-side--focused" : ""}`}
          >
            <span className="matchup-abbr">{game.away_abbr}</span>
            <span className="matchup-prob tabular">{formatPercent(awayProb)}</span>
          </div>

          <span className="matchup-at" aria-label="at">
            @
          </span>

          <div
            className={`matchup-side matchup-side--home${homeFav ? " matchup-side--favorite" : ""}${homeFocused ? " matchup-side--focused" : ""}`}
          >
            <span className="matchup-prob tabular">{formatPercent(homeProb)}</span>
            <span className="matchup-abbr">{game.home_abbr}</span>
          </div>
        </div>

        <div
          className="split-bar"
          role="img"
          aria-label={`${game.away_abbr} ${formatPercent(awayProb)} at ${game.home_abbr} ${formatPercent(homeProb)}`}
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
      </a>
    );
  };

  if (layout === "team") {
    return (
      <section
        className="games-section"
        aria-label={`Upcoming ${windowDays}-day team schedule`}
      >
        <div className="games-grid games-grid--team">
          {sortedGames.map((game) => renderGameCard(game, true))}
        </div>
      </section>
    );
  }

  return (
    <section
      className="games-section"
      aria-label={`Upcoming ${windowDays}-day schedule`}
    >
      {groupedDates.map(([dateStr, dayGames]) => (
        <div key={dateStr} className="date-group">
          <h2 className="date-group-header">
            <span>{formatIsoDateLong(dateStr)}</span>
            <span className="date-group-count tabular">
              {dayGames.length} {dayGames.length === 1 ? "game" : "games"}
            </span>
          </h2>

          <div className="games-grid">
            {dayGames.map((game) => renderGameCard(game, false))}
          </div>
        </div>
      ))}
    </section>
  );
}
