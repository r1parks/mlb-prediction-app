import type { TeamStanding } from "../types";
import { SHARED_STAT_GROUPS, computeMatchupHighlight } from "../lib/stats";

interface SingleTeamStatTablesProps {
  mode: "single";
  team: TeamStanding;
}

interface MatchupStatTablesProps {
  mode: "matchup";
  awayTeam: TeamStanding;
  homeTeam: TeamStanding;
}

type StatTablesProps = SingleTeamStatTablesProps | MatchupStatTablesProps;

export function StatTables(props: StatTablesProps) {
  if (props.mode === "single") {
    const { team } = props;
    return (
      <div className="stat-tables-stack">
        {SHARED_STAT_GROUPS.map((group) => (
          <section
            key={group.id}
            className="stat-group-card"
            aria-labelledby={`stat-group-${group.id}`}
          >
            <h2 id={`stat-group-${group.id}`} className="stat-group-title">
              {group.title}
            </h2>
            <table className="stat-table stat-table--single">
              <tbody>
                {group.metrics.map((metric) => (
                  <tr key={metric.id}>
                    <th scope="row" className="stat-label-cell">
                      {metric.label}
                    </th>
                    <td className="stat-value-cell tabular">
                      {metric.format(team)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        ))}
      </div>
    );
  }

  const { awayTeam, homeTeam } = props;
  return (
    <div className="stat-tables-stack">
      <div className="matchup-legend-bar" aria-label="Stat comparison color key">
        <span className="matchup-legend-swatches" aria-hidden="true">
          <span
            className="matchup-legend-swatch"
            style={{ backgroundColor: "rgba(34, 197, 94, 0.14)" }}
          />
          <span
            className="matchup-legend-swatch"
            style={{ backgroundColor: "rgba(34, 197, 94, 0.30)" }}
          />
          <span
            className="matchup-legend-swatch"
            style={{ backgroundColor: "rgba(34, 197, 94, 0.48)" }}
          />
        </span>
        <span>Brighter green = bigger edge (close ties stay neutral)</span>
      </div>

      {SHARED_STAT_GROUPS.map((group) => (
        <section
          key={group.id}
          className="stat-group-card"
          aria-labelledby={`matchup-group-${group.id}`}
        >
          <h2 id={`matchup-group-${group.id}`} className="stat-group-title">
            {group.title}
          </h2>
          <table className="stat-table stat-table--matchup">
            <thead>
              <tr>
                <th scope="col" className="matchup-col-team matchup-col-team--away">
                  <span className="matchup-col-abbr">{awayTeam.abbr}</span>
                  <span className="matchup-col-role">Away</span>
                </th>
                <th scope="col" className="matchup-col-metric">
                  Stat
                </th>
                <th scope="col" className="matchup-col-team matchup-col-team--home">
                  <span className="matchup-col-abbr">{homeTeam.abbr}</span>
                  <span className="matchup-col-role">Home</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {group.metrics.map((metric) => {
                const awayVal = metric.getValue(awayTeam);
                const homeVal = metric.getValue(homeTeam);
                const hl = computeMatchupHighlight(
                  awayVal,
                  homeVal,
                  metric.direction,
                  metric.fullScale,
                  metric.displayDecimals
                );
                return (
                  <tr key={metric.id}>
                    <td
                      className="matchup-stat-cell matchup-stat-cell--away tabular"
                      style={hl.awayStyle}
                      data-winner={hl.winner === "away" ? "true" : undefined}
                    >
                      {metric.format(awayTeam)}
                    </td>
                    <th scope="row" className="matchup-metric-cell">
                      {metric.label}
                    </th>
                    <td
                      className="matchup-stat-cell matchup-stat-cell--home tabular"
                      style={hl.homeStyle}
                      data-winner={hl.winner === "home" ? "true" : undefined}
                    >
                      {metric.format(homeTeam)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </section>
      ))}
    </div>
  );
}
