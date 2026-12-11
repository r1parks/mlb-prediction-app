import { describe, expect, it } from "vitest";
import type { ScheduledGame } from "../types";
import {
  addDaysIso,
  filterGamesWithinDays,
  findNearestDate,
  getDoubleheaderLabels,
  getTeamNickname,
} from "./format";

describe("getTeamNickname", () => {
  it("extracts concise MLB nicknames including multi-word and single-word club names", () => {
    expect(getTeamNickname("Los Angeles Dodgers")).toBe("Dodgers");
    expect(getTeamNickname("New York Yankees")).toBe("Yankees");
    expect(getTeamNickname("Boston Red Sox")).toBe("Red Sox");
    expect(getTeamNickname("Chicago White Sox")).toBe("White Sox");
    expect(getTeamNickname("Toronto Blue Jays")).toBe("Blue Jays");
    expect(getTeamNickname("Athletics")).toBe("Athletics");
    expect(getTeamNickname("Arizona Diamondbacks")).toBe("Diamondbacks");
  });
});

function makeGame(overrides: Partial<ScheduledGame>): ScheduledGame {
  return {
    game_pk: 1,
    date: "2026-07-01",
    game_datetime: "2026-07-01T23:10:00Z",
    start_time_tbd: false,
    away_team_id: 119,
    away_abbr: "LAD",
    home_team_id: 133,
    home_abbr: "ATH",
    home_win_prob: 0.4,
    game_number: 1,
    ...overrides,
  };
}

describe("addDaysIso and filterGamesWithinDays", () => {
  it("handles month and leap-year boundaries cleanly", () => {
    expect(addDaysIso("2026-06-28", 6)).toBe("2026-07-04");
    expect(addDaysIso("2026-12-28", 6)).toBe("2027-01-03");
    expect(addDaysIso("2024-02-28", 1)).toBe("2024-02-29");
  });

  it("filters 7-day vs 14-day windows inclusively and excludes past dates", () => {
    const games: ScheduledGame[] = [
      makeGame({ game_pk: 1, date: "2026-06-27" }), // before asOfDate
      makeGame({ game_pk: 2, date: "2026-06-28" }), // day 1
      makeGame({ game_pk: 3, date: "2026-07-04" }), // day 7 (month boundary)
      makeGame({ game_pk: 4, date: "2026-07-05" }), // day 8
      makeGame({ game_pk: 5, date: "2026-07-11" }), // day 14
      makeGame({ game_pk: 6, date: "2026-07-12" }), // day 15
    ];

    expect(
      filterGamesWithinDays(games, "2026-06-28", 7).map((g) => g.game_pk)
    ).toEqual([2, 3]);
    expect(
      filterGamesWithinDays(games, "2026-06-28", 14).map((g) => g.game_pk)
    ).toEqual([2, 3, 4, 5]);
  });
});

describe("findNearestDate", () => {
  const dates = ["2026-03-25", "2026-07-01", "2026-07-10", "2026-11-01"];

  it("handles empty list, exact matches, clamping, and closest intermediate date", () => {
    expect(findNearestDate([], "2026-07-01")).toBeNull();
    expect(findNearestDate(dates, "2026-07-01")).toBe("2026-07-01");
    expect(findNearestDate(dates, "2026-01-01")).toBe("2026-03-25");
    expect(findNearestDate(dates, "2026-12-31")).toBe("2026-11-01");
    expect(findNearestDate(dates, "2026-07-03")).toBe("2026-07-01");
    expect(findNearestDate(dates, "2026-07-08")).toBe("2026-07-10");
  });
});

describe("getDoubleheaderLabels", () => {
  it("tags same-day same-matchup doubleheaders with G1/G2 and ignores normal games", () => {
    const games: ScheduledGame[] = [
      makeGame({ game_pk: 10, date: "2026-07-01", game_number: 1 }),
      makeGame({ game_pk: 11, date: "2026-07-01", game_number: 2 }),
      makeGame({ game_pk: 12, date: "2026-07-02", game_number: 1 }),
      makeGame({
        game_pk: 13,
        date: "2026-07-01",
        away_team_id: 147,
        home_team_id: 111,
        game_number: 1,
      }),
    ];

    const labels = getDoubleheaderLabels(games);
    expect(labels.get(10)).toBe("G1");
    expect(labels.get(11)).toBe("G2");
    expect(labels.has(12)).toBe(false);
    expect(labels.has(13)).toBe(false);
  });
});
