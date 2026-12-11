import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Division, League, TeamStanding } from "../types";
import {
  formatExpectedRecord,
  formatPercent,
  formatRunDiff,
  getTeamNickname,
} from "../lib/format";
import { getStrengthRating } from "../lib/stats";

type FilterValue = "ALL" | League | Division;

type SortKey =
  | "club"
  | "record"
  | "strength_rating"
  | "run_diff"
  | "proj_wins"
  | "div_prob"
  | "playoff_prob"
  | "ws_prob";

type SortDir = "asc" | "desc";

const LEAGUE_FILTERS: readonly { value: FilterValue; label: string }[] = [
  { value: "ALL", label: "All MLB" },
  { value: "AL", label: "AL" },
  { value: "NL", label: "NL" },
];

const DIVISION_FILTERS: readonly Division[] = [
  "AL East",
  "AL Central",
  "AL West",
  "NL East",
  "NL Central",
  "NL West",
];

function winPct(team: TeamStanding): number {
  const played = team.wins + team.losses;
  return played > 0 ? team.wins / played : 0.5;
}

function compareTeams(a: TeamStanding, b: TeamStanding, key: SortKey, dir: SortDir): number {
  let diff = 0;
  switch (key) {
    case "club":
      diff = a.name.localeCompare(b.name);
      break;
    case "record":
      diff = winPct(a) - winPct(b) || a.wins - b.wins || a.run_diff - b.run_diff;
      break;
    case "strength_rating": {
      const sa = getStrengthRating(a) ?? -1;
      const sb = getStrengthRating(b) ?? -1;
      diff = sa - sb || a.proj_wins - b.proj_wins;
      break;
    }
    case "run_diff":
      diff = a.run_diff - b.run_diff;
      break;
    case "proj_wins":
      diff = a.proj_wins - b.proj_wins || a.ws_prob - b.ws_prob;
      break;
    case "div_prob":
      diff = a.div_prob - b.div_prob || a.proj_wins - b.proj_wins;
      break;
    case "playoff_prob":
      diff = a.playoff_prob - b.playoff_prob || a.proj_wins - b.proj_wins;
      break;
    case "ws_prob":
      diff = a.ws_prob - b.ws_prob || a.proj_wins - b.proj_wins;
      break;
  }
  if (diff === 0) {
    diff = a.abbr.localeCompare(b.abbr);
  }
  return dir === "asc" ? diff : -diff;
}

interface StandingsTableProps {
  teams: readonly TeamStanding[];
  buildTeamUrl: (abbr: string) => string;
  onSelectTeam: (abbr: string) => void;
}

export function StandingsTable({
  teams,
  buildTeamUrl,
  onSelectTeam,
}: StandingsTableProps) {
  const [filter, setFilter] = useState<FilterValue>("ALL");
  const [sortKey, setSortKey] = useState<SortKey>("proj_wins");
  const [sortDir, setSortDir] = useState<SortDir>("desc");
  const [scrollState, setScrollState] = useState({ left: false, right: false });
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const updateScrollState = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const left = el.scrollLeft > 2;
    const right = el.scrollLeft + el.clientWidth < el.scrollWidth - 2;
    setScrollState((prev) =>
      prev.left === left && prev.right === right ? prev : { left, right }
    );
  }, []);

  useEffect(() => {
    updateScrollState();
    const el = scrollRef.current;
    if (!el || typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", updateScrollState);
      return () => window.removeEventListener("resize", updateScrollState);
    }
    const ro = new ResizeObserver(updateScrollState);
    ro.observe(el);
    return () => ro.disconnect();
  }, [updateScrollState, teams.length, filter]);

  const filteredAndSorted = useMemo(() => {
    const filtered = teams.filter((team) => {
      if (filter === "ALL") return true;
      if (filter === "AL" || filter === "NL") return team.league === filter;
      return team.division === filter;
    });
    return [...filtered].sort((a, b) => compareTeams(a, b, sortKey, sortDir));
  }, [teams, filter, sortKey, sortDir]);

  const handleSort = (key: SortKey) => {
    if (key === sortKey) {
      setSortDir((prev) => (prev === "desc" ? "asc" : "desc"));
    } else {
      setSortKey(key);
      setSortDir(key === "club" ? "asc" : "desc");
    }
  };

  const renderSortHeader = (key: SortKey, label: string, className = "") => {
    const isActive = sortKey === key;
    const arrow = isActive ? (sortDir === "desc" ? "▼" : "▲") : "↕";
    return (
      <th
        className={className}
        scope="col"
        aria-sort={isActive ? (sortDir === "desc" ? "descending" : "ascending") : "none"}
      >
        <button
          id={`sort-col-${key}`}
          type="button"
          className={`sort-btn${isActive ? " sort-btn--active" : ""}`}
          onClick={() => handleSort(key)}
        >
          <span>{label}</span>
          <span
            className={`sort-arrow${isActive ? "" : " sort-arrow--idle"}`}
            aria-hidden="true"
          >
            {arrow}
          </span>
        </button>
      </th>
    );
  };

  const showDivisionSublabel = filter === "ALL" || filter === "AL" || filter === "NL";
  const tableCardClasses = [
    "table-card",
    scrollState.left ? "table-card--scroll-left" : "",
    scrollState.right ? "table-card--scroll-right" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <section aria-label="MLB standings and projections">
      <div className="toolbar">
        <div className="filter-group" role="group" aria-label="Filter by league or division">
          {LEAGUE_FILTERS.map((opt) => (
            <button
              key={opt.value}
              id={`filter-${opt.value.toLowerCase()}`}
              type="button"
              className={`filter-pill${filter === opt.value ? " filter-pill--active" : ""}`}
              aria-pressed={filter === opt.value}
              onClick={() => setFilter(opt.value)}
            >
              {opt.label}
            </button>
          ))}
          <span className="filter-divider" aria-hidden="true" />
          {DIVISION_FILTERS.map((div) => (
            <button
              key={div}
              id={`filter-${div.toLowerCase().replace(/\s+/g, "-")}`}
              type="button"
              className={`filter-pill${filter === div ? " filter-pill--active" : ""}`}
              aria-pressed={filter === div}
              onClick={() => setFilter(div)}
            >
              {div}
            </button>
          ))}
        </div>

        <span className="table-caption tabular">
          Showing {filteredAndSorted.length} of {teams.length} clubs
        </span>
      </div>

      <div className={tableCardClasses}>
        <div
          ref={scrollRef}
          className="table-scroll"
          onScroll={updateScrollState}
        >
          <table className="standings-table">
            <thead>
              <tr>
                {renderSortHeader("club", "Club", "col-club")}
                {renderSortHeader("record", "W–L")}
                {renderSortHeader("strength_rating", "Strength")}
                {renderSortHeader("run_diff", "RD")}
                {renderSortHeader("proj_wins", "Proj W–L")}
                {renderSortHeader("div_prob", "Div %")}
                {renderSortHeader("playoff_prob", "Playoff %")}
                {renderSortHeader("ws_prob", "WS %")}
              </tr>
            </thead>
            <tbody>
              {filteredAndSorted.map((team) => {
                const rdClass =
                  team.run_diff > 0
                    ? "rd-pos"
                    : team.run_diff < 0
                      ? "rd-neg"
                      : "rd-zero";
                const sr = getStrengthRating(team);
                const srClass =
                  sr === null
                    ? "strength-cell--muted"
                    : sr >= 0.54
                      ? "strength-cell--high"
                      : sr <= 0.46
                        ? "strength-cell--low"
                        : "";
                const divPctWidth = Math.min(100, Math.max(0, team.div_prob * 100));
                const playoffPctWidth = Math.min(100, Math.max(0, team.playoff_prob * 100));
                const wsPctWidth = Math.min(100, Math.max(0, team.ws_prob * 100));
                const nickname = getTeamNickname(team.name);

                return (
                  <tr key={team.team_id}>
                    <td className="col-club">
                      <a
                        id={`team-link-${team.abbr.toLowerCase()}`}
                        href={buildTeamUrl(team.abbr)}
                        className="club-cell club-link"
                        onClick={(e) => {
                          if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) {
                            return;
                          }
                          e.preventDefault();
                          onSelectTeam(team.abbr);
                        }}
                      >
                        <span className="club-abbr">{team.abbr}</span>
                        <div className="club-name-group">
                          <span className="club-name club-name--full">{team.name}</span>
                          <span className="club-name club-name--short">{nickname}</span>
                          {showDivisionSublabel && (
                            <span className="club-div">{team.division}</span>
                          )}
                        </div>
                      </a>
                    </td>
                    <td className="tabular">
                      {team.wins}–{team.losses}
                    </td>
                    <td className={`tabular strength-cell ${srClass}`}>
                      {formatPercent(sr)}
                    </td>
                    <td className={`tabular ${rdClass}`}>
                      {formatRunDiff(team.run_diff)}
                    </td>
                    <td className="tabular proj-cell">
                      {formatExpectedRecord(team.proj_wins, team.proj_losses)}
                    </td>
                    <td className="tabular prob-cell">
                      <div className="prob-wrap">
                        <span
                          className={`prob-value${team.div_prob < 0.0005 ? " prob-value--muted" : ""}`}
                        >
                          {formatPercent(team.div_prob)}
                        </span>
                        <div className="prob-bar-track" aria-hidden="true">
                          <div
                            className="prob-bar-fill"
                            style={{ width: `${divPctWidth}%` }}
                          />
                        </div>
                      </div>
                    </td>
                    <td className="tabular prob-cell">
                      <div className="prob-wrap">
                        <span
                          className={`prob-value${team.playoff_prob < 0.0005 ? " prob-value--muted" : ""}`}
                        >
                          {formatPercent(team.playoff_prob)}
                        </span>
                        <div className="prob-bar-track" aria-hidden="true">
                          <div
                            className="prob-bar-fill"
                            style={{ width: `${playoffPctWidth}%` }}
                          />
                        </div>
                      </div>
                    </td>
                    <td className="tabular prob-cell">
                      <div className="prob-wrap">
                        <span
                          className={`prob-value${team.ws_prob < 0.0005 ? " prob-value--muted" : ""}`}
                        >
                          {formatPercent(team.ws_prob)}
                        </span>
                        <div className="prob-bar-track" aria-hidden="true">
                          <div
                            className="prob-bar-fill prob-bar-fill--ws"
                            style={{ width: `${wsPctWidth}%` }}
                          />
                        </div>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
