import { useMemo } from "react";
import type { IsoDate, ScheduledGame, SeasonPhase } from "../types";
import {
  formatIsoDateLong,
  formatLocalStartTime,
  formatPercent,
  getDoubleheaderLabels,
} from "../lib/format";

interface UpcomingGamesProps {
  games: readonly ScheduledGame[];
  seasonPhase: SeasonPhase;
}

export function UpcomingGames({ games, seasonPhase }: UpcomingGamesProps) {
  const { groupedDates, dhLabels } = useMemo(() => {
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
      groupedDates: Array.from(groups.entries()),
      dhLabels: getDoubleheaderLabels(sorted),
    };
  }, [games]);

  if (groupedDates.length === 0) {
    return (
      <section className="state-panel" aria-label="No upcoming games">
        <h2>No Upcoming Games Scheduled</h2>
        <p>
          {seasonPhase === "offseason"
            ? "The season has concluded. Upcoming game win probabilities will return 14 days before Opening Day."
            : seasonPhase === "postseason"
              ? "No resolved postseason matchups are scheduled in the next 7 days while active series conclude."
              : "There are no scheduled games within the next 7 days."}
        </p>
      </section>
    );
  }

  return (
    <section className="games-section" aria-label="Upcoming 7-day schedule">
      {groupedDates.map(([dateStr, dayGames]) => (
        <div key={dateStr} className="date-group">
          <h2 className="date-group-header">
            <span>{formatIsoDateLong(dateStr)}</span>
            <span className="date-group-count tabular">
              {dayGames.length} {dayGames.length === 1 ? "game" : "games"}
            </span>
          </h2>

          <div className="games-grid">
            {dayGames.map((game) => {
              const homeProb = game.home_win_prob;
              const awayProb = 1 - homeProb;
              const homeFav = homeProb >= 0.5;
              const awayFav = awayProb > 0.5;
              const dhLabel = dhLabels.get(game.game_pk);
              const awayWidth = Math.max(2, Math.min(98, awayProb * 100));
              const homeWidth = 100 - awayWidth;

              return (
                <article key={game.game_pk} className="game-card">
                  <div className="game-meta">
                    <span className="game-time tabular">
                      {formatLocalStartTime(game)}
                    </span>
                    {dhLabel && (
                      <span className="dh-badge" title={`Doubleheader Game ${dhLabel === "G2" ? 2 : 1}`}>
                        {dhLabel}
                      </span>
                    )}
                  </div>

                  <div className="matchup-row">
                    <div
                      className={`matchup-side matchup-side--away${awayFav ? " matchup-side--favorite" : ""}`}
                    >
                      <span className="matchup-abbr">{game.away_abbr}</span>
                      <span className="matchup-prob tabular">{formatPercent(awayProb)}</span>
                    </div>

                    <span className="matchup-at" aria-label="at">
                      @
                    </span>

                    <div
                      className={`matchup-side matchup-side--home${homeFav ? " matchup-side--favorite" : ""}`}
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
                </article>
              );
            })}
          </div>
        </div>
      ))}
    </section>
  );
}
