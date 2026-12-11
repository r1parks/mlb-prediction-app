import { describe, expect, it } from "vitest";
import type { SnapshotIndex, TeamStanding } from "../types";
import {
  buildAppUrl,
  findTeamByAbbr,
  isDateInputInBounds,
  parseRoute,
  resolveDateChangeRoute,
  resolveSnapshotTarget,
} from "./routing";

const SAMPLE_INDEX: SnapshotIndex = {
  updated_at: "2026-11-01T12:00:00Z",
  latest_date: "2026-11-01",
  latest_revision: "20261101T120000Z",
  dates: ["2026-03-25", "2026-07-01", "2026-07-02", "2026-11-01"],
};

function makeTeam(abbr: string, teamId: number): TeamStanding {
  return {
    team_id: teamId,
    abbr,
    name: `Club ${abbr}`,
    league: "AL",
    division: "AL West",
    wins: 40,
    losses: 40,
    remaining_games: 82,
    run_diff: 0,
    strength_rating: 0.5,
    proj_wins: 81,
    proj_losses: 81,
    div_prob: 0.2,
    playoff_prob: 0.4,
    ws_prob: 0.03,
    team_stats: {
      games_played: 80,
      win_pct: 0.5,
      runs_per_game: 4.5,
      runs_allowed_per_game: 4.5,
      run_diff_per_game: 0,
      hits_per_game: 8.5,
      errors_per_game: 0.5,
      woba: 0.315,
      pitch_fip: 4.0,
      pitch_k_bb_pct: 0.14,
    },
    model_metrics: {},
  };
}

describe("parseRoute", () => {
  it("parses root and normalizes trailing slashes", () => {
    expect(parseRoute("/", "")).toEqual({ kind: "home", requestedDate: null });
    expect(parseRoute("///", "?date=2026-07-01")).toEqual({
      kind: "home",
      requestedDate: "2026-07-01",
    });
  });

  it("marks legacy /historical routes for redirect", () => {
    expect(parseRoute("/historical", "?date=2026-07-01")).toEqual({
      kind: "home",
      requestedDate: "2026-07-01",
      legacyHistorical: true,
    });
    expect(parseRoute("/historical/", "")).toEqual({
      kind: "home",
      requestedDate: null,
      legacyHistorical: true,
    });
  });

  it("parses team routes case-insensitively and handles trailing slashes", () => {
    expect(parseRoute("/team/lad", "?date=2026-07-01")).toEqual({
      kind: "team",
      abbr: "LAD",
      requestedDate: "2026-07-01",
    });
    expect(parseRoute("/team/NYY/", "")).toEqual({
      kind: "team",
      abbr: "NYY",
      requestedDate: null,
    });
    // Invalid team abbr falls back to home
    expect(parseRoute("/team/12345", "")).toEqual({
      kind: "home",
      requestedDate: null,
    });
  });

  it("parses valid positive integer gamePks and rejects invalid ones", () => {
    expect(parseRoute("/game/824985", "?date=2026-07-01")).toEqual({
      kind: "game",
      gamePk: 824985,
      requestedDate: "2026-07-01",
    });
    expect(parseRoute("/game/0", "")).toEqual({
      kind: "home",
      requestedDate: null,
    });
    expect(parseRoute("/game/notanumber", "")).toEqual({
      kind: "home",
      requestedDate: null,
    });
  });

  it("ignores malformed ?date= query parameters", () => {
    expect(parseRoute("/team/LAD", "?date=July-1-2026")).toEqual({
      kind: "team",
      abbr: "LAD",
      requestedDate: null,
    });
    expect(parseRoute("/", "?date=2026-7-1")).toEqual({
      kind: "home",
      requestedDate: null,
    });
  });
});

describe("buildAppUrl", () => {
  it("round-trips home, team, and game URLs with and without pinned dates", () => {
    expect(buildAppUrl({ kind: "home" }, null)).toBe("/");
    expect(buildAppUrl({ kind: "home" }, "2026-07-01")).toBe("/?date=2026-07-01");
    expect(buildAppUrl({ kind: "team", abbr: "lad" }, null)).toBe("/team/LAD");
    expect(buildAppUrl({ kind: "team", abbr: "lad" }, "2026-07-01")).toBe(
      "/team/LAD?date=2026-07-01"
    );
    expect(buildAppUrl({ kind: "game", gamePk: 824985 }, "2026-07-01")).toBe(
      "/game/824985?date=2026-07-01"
    );

    const url = buildAppUrl({ kind: "team", abbr: "ATH" }, "2026-07-01");
    const [pathname, search = ""] = url.split("?");
    expect(parseRoute(pathname, search ? `?${search}` : "")).toEqual({
      kind: "team",
      abbr: "ATH",
      requestedDate: "2026-07-01",
    });
  });
});

describe("resolveSnapshotTarget", () => {
  it("returns empty target when index is missing", () => {
    expect(resolveSnapshotTarget(null, null)).toEqual({
      effectiveDate: null,
      pinnedDate: null,
      revision: undefined,
      isHistorical: false,
      fallbackFromDate: null,
      shouldNormalizeUrl: false,
    });
  });

  it("resolves null requestedDate to latest with revision", () => {
    expect(resolveSnapshotTarget(SAMPLE_INDEX, null)).toEqual({
      effectiveDate: "2026-11-01",
      pinnedDate: null,
      revision: "20261101T120000Z",
      isHistorical: false,
      fallbackFromDate: null,
      shouldNormalizeUrl: false,
    });
  });

  it("drops ?date= when requestedDate explicitly equals latest_date", () => {
    expect(resolveSnapshotTarget(SAMPLE_INDEX, "2026-11-01")).toEqual({
      effectiveDate: "2026-11-01",
      pinnedDate: null,
      revision: "20261101T120000Z",
      isHistorical: false,
      fallbackFromDate: null,
      shouldNormalizeUrl: true,
    });
  });

  it("keeps exact historical dates pinned without revision cache-buster", () => {
    expect(resolveSnapshotTarget(SAMPLE_INDEX, "2026-07-01")).toEqual({
      effectiveDate: "2026-07-01",
      pinnedDate: "2026-07-01",
      revision: undefined,
      isHistorical: true,
      fallbackFromDate: null,
      shouldNormalizeUrl: false,
    });
  });

  it("normalizes offseason future dates resolving to latest_date as non-historical", () => {
    // Bug 2 regression test: ?date=2026-12-10 snaps to latest_date 2026-11-01
    expect(resolveSnapshotTarget(SAMPLE_INDEX, "2026-12-10")).toEqual({
      effectiveDate: "2026-11-01",
      pinnedDate: null,
      revision: "20261101T120000Z",
      isHistorical: false,
      fallbackFromDate: "2026-12-10",
      shouldNormalizeUrl: true,
    });
  });

  it("normalizes missing mid-season dates to the nearest historical snapshot", () => {
    expect(resolveSnapshotTarget(SAMPLE_INDEX, "2026-07-05")).toEqual({
      effectiveDate: "2026-07-02",
      pinnedDate: "2026-07-02",
      revision: undefined,
      isHistorical: true,
      fallbackFromDate: "2026-07-05",
      shouldNormalizeUrl: true,
    });
  });
});

describe("resolveDateChangeRoute", () => {
  it("keeps home and team routes on date change, and returns game routes to home", () => {
    expect(
      resolveDateChangeRoute({ kind: "home", requestedDate: null }, "2026-07-01")
    ).toEqual({ kind: "home", requestedDate: "2026-07-01" });

    expect(
      resolveDateChangeRoute(
        { kind: "team", abbr: "LAD", requestedDate: "2026-07-01" },
        "2026-03-25"
      )
    ).toEqual({ kind: "team", abbr: "LAD", requestedDate: "2026-03-25" });

    // Bug 3 regression test: changing date on /game/:pk avoids dead-end Matchup Not Found
    expect(
      resolveDateChangeRoute(
        { kind: "game", gamePk: 824985, requestedDate: "2026-07-01" },
        "2026-07-02"
      )
    ).toEqual({ kind: "home", requestedDate: "2026-07-02" });
  });
});

describe("isDateInputInBounds", () => {
  it("rejects partial typed years and out-of-range dates, accepts in-bounds dates", () => {
    expect(isDateInputInBounds("0002-07-01", "2026-03-25", "2026-11-01")).toBe(false);
    expect(isDateInputInBounds("0020-07-01", "2026-03-25", "2026-11-01")).toBe(false);
    expect(isDateInputInBounds("0202-07-01", "2026-03-25", "2026-11-01")).toBe(false);
    expect(isDateInputInBounds("2026-03-24", "2026-03-25", "2026-11-01")).toBe(false);
    expect(isDateInputInBounds("2026-11-02", "2026-03-25", "2026-11-01")).toBe(false);
    expect(isDateInputInBounds("", "2026-03-25", "2026-11-01")).toBe(false);

    expect(isDateInputInBounds("2026-03-25", "2026-03-25", "2026-11-01")).toBe(true);
    expect(isDateInputInBounds("2026-07-01", "2026-03-25", "2026-11-01")).toBe(true);
    expect(isDateInputInBounds("2026-11-01", "2026-03-25", "2026-11-01")).toBe(true);
  });
});

describe("findTeamByAbbr", () => {
  it("resolves exact matches and cross-season franchise aliases like OAK <-> ATH", () => {
    const teams2024 = [makeTeam("OAK", 133), makeTeam("LAD", 119)];
    const teams2026 = [makeTeam("ATH", 133), makeTeam("LAD", 119)];

    expect(findTeamByAbbr(teams2026, "lad")?.team_id).toBe(119);
    expect(findTeamByAbbr(teams2024, "ATH")?.abbr).toBe("OAK");
    expect(findTeamByAbbr(teams2026, "OAK")?.abbr).toBe("ATH");
    expect(findTeamByAbbr(teams2026, "ZZZ")).toBeNull();
  });
});
