import { describe, expect, it } from "vitest";
import type { TeamStanding } from "../types";
import {
  SHARED_STAT_GROUPS,
  computeLeagueAverages,
  computeMatchupHighlight,
  computeTeamStatHighlight,
  getStrengthRating,
} from "./stats";

function extractAlpha(bg: string | undefined, rgbPrefix = "34,\\s*197,\\s*94"): number {
  if (!bg) return 0;
  const match = bg.match(new RegExp(`rgba\\(${rgbPrefix},\\s*([0-9.]+)\\)`));
  return match ? Number(match[1]) : 0;
}

describe("computeMatchupHighlight", () => {
  it("highlights the higher value when direction is higher", () => {
    const awayBetter = computeMatchupHighlight(0.35, 0.31, "higher", 0.05, 3);
    expect(awayBetter.winner).toBe("away");
    expect(awayBetter.awayStyle).toBeDefined();
    expect(awayBetter.homeStyle).toBeUndefined();

    const homeBetter = computeMatchupHighlight(0.3, 0.34, "higher", 0.05, 3);
    expect(homeBetter.winner).toBe("home");
    expect(homeBetter.homeStyle).toBeDefined();
    expect(homeBetter.awayStyle).toBeUndefined();
  });

  it("highlights the lower value when direction is lower (RA/G, FIP, E/G)", () => {
    const lowerAway = computeMatchupHighlight(3.46, 4.78, "lower", 1.1, 2);
    expect(lowerAway.winner).toBe("away");
    expect(lowerAway.awayStyle).toBeDefined();
    expect(lowerAway.homeStyle).toBeUndefined();

    const lowerHome = computeMatchupHighlight(0.55, 0.3, "lower", 0.35, 2);
    expect(lowerHome.winner).toBe("home");
    expect(lowerHome.homeStyle).toBeDefined();
    expect(lowerHome.awayStyle).toBeUndefined();
  });

  it("stays neutral on exact ties, null/NaN values, and ties at display precision", () => {
    expect(computeMatchupHighlight(4.52, 4.52, "higher", 1.5, 2)).toEqual({
      winner: "tie",
      intensity: 0,
    });
    expect(computeMatchupHighlight(null, 4.5, "higher", 1.5, 2)).toEqual({
      winner: "tie",
      intensity: 0,
    });
    expect(computeMatchupHighlight(4.5, Number.NaN, "lower", 1.5, 2)).toEqual({
      winner: "tie",
      intensity: 0,
    });

    // Both display as "4.52" at 2 decimals -> should stay neutral instead of highlighting
    expect(computeMatchupHighlight(4.524, 4.518, "higher", 1.5, 2)).toEqual({
      winner: "tie",
      intensity: 0,
    });
    // Both display as "85.0" at 1 decimal -> neutral
    expect(computeMatchupHighlight(85.04, 84.97, "higher", 24, 1)).toEqual({
      winner: "tie",
      intensity: 0,
    });

    // Trivial gaps below 5% of fullScale stay neutral (e.g. Runs/G 3.99 vs 4.01, Errors/G 0.65 vs 0.64)
    expect(computeMatchupHighlight(3.99, 4.01, "higher", 1.5, 2)).toEqual({
      winner: "tie",
      intensity: 0,
    });
    expect(computeMatchupHighlight(0.65, 0.64, "lower", 0.35, 2)).toEqual({
      winner: "tie",
      intensity: 0,
    });
  });

  it("scales alpha smoothly with diff magnitude and clamps at fullScale", () => {
    const small = computeMatchupHighlight(4.65, 4.5, "higher", 1.5, 2);
    const medium = computeMatchupHighlight(5.2, 4.5, "higher", 1.5, 2);
    const huge = computeMatchupHighlight(8.0, 4.5, "higher", 1.5, 2);
    const evenHuger = computeMatchupHighlight(12.0, 4.5, "higher", 1.5, 2);

    const aSmall = extractAlpha(small.awayStyle?.backgroundColor);
    const aMed = extractAlpha(medium.awayStyle?.backgroundColor);
    const aHuge = extractAlpha(huge.awayStyle?.backgroundColor);
    const aEvenHuger = extractAlpha(evenHuger.awayStyle?.backgroundColor);

    expect(aSmall).toBeGreaterThan(0.08);
    expect(aMed).toBeGreaterThan(aSmall);
    expect(aHuge).toBeGreaterThan(aMed);
    expect(aHuge).toBeCloseTo(0.5, 3);
    expect(aEvenHuger).toBeCloseTo(0.5, 3);
    expect(huge.intensity).toBe(1);
  });
});

describe("computeTeamStatHighlight and computeLeagueAverages", () => {
  it("shades green above league avg and red below league avg (respecting lower-is-better)", () => {
    // Higher-is-better (wOBA, fullScale 0.05 -> teamScale 0.025)
    const strongBat = computeTeamStatHighlight(0.34, 0.315, "higher", 0.05, 3);
    expect(strongBat.polarity).toBe("above");
    expect(extractAlpha(strongBat.style?.backgroundColor, "34,\\s*197,\\s*94")).toBeCloseTo(
      0.5,
      3
    );

    const weakBat = computeTeamStatHighlight(0.295, 0.315, "higher", 0.05, 3);
    expect(weakBat.polarity).toBe("below");
    expect(extractAlpha(weakBat.style?.backgroundColor, "239,\\s*68,\\s*68")).toBeGreaterThan(
      0.3
    );

    // Lower-is-better (FIP, fullScale 1.1 -> teamScale 0.55)
    const aceStaff = computeTeamStatHighlight(3.6, 4.15, "lower", 1.1, 2);
    expect(aceStaff.polarity).toBe("above");
    expect(extractAlpha(aceStaff.style?.backgroundColor, "34,\\s*197,\\s*94")).toBeCloseTo(
      0.5,
      3
    );

    const poorStaff = computeTeamStatHighlight(4.7, 4.15, "lower", 1.1, 2);
    expect(poorStaff.polarity).toBe("below");
    expect(extractAlpha(poorStaff.style?.backgroundColor, "239,\\s*68,\\s*68")).toBeCloseTo(
      0.42,
      3
    );
  });

  it("keeps near-average, tied, and null values neutral", () => {
    // Within 5% deadzone of teamScale (0.75 * 0.05 = 0.0375)
    expect(computeTeamStatHighlight(4.47, 4.45, "higher", 1.5, 2)).toEqual({
      polarity: "neutral",
      intensity: 0,
    });
    expect(computeTeamStatHighlight(null, 4.45, "higher", 1.5, 2)).toEqual({
      polarity: "neutral",
      intensity: 0,
    });
    expect(computeTeamStatHighlight(4.45, null, "higher", 1.5, 2)).toEqual({
      polarity: "neutral",
      intensity: 0,
    });
  });

  it("computes unweighted league averages across teams and handles preseason nulls", () => {
    const teamA: TeamStanding = {
      team_id: 119,
      abbr: "LAD",
      name: "Los Angeles Dodgers",
      league: "NL",
      division: "NL West",
      wins: 60,
      losses: 40,
      remaining_games: 62,
      run_diff: 120,
      strength_rating: 0.6,
      proj_wins: 96,
      proj_losses: 66,
      div_prob: 0.8,
      playoff_prob: 0.95,
      ws_prob: 0.2,
      team_stats: {
        games_played: 100,
        win_pct: 0.6,
        runs_per_game: 5.2,
        runs_allowed_per_game: 3.6,
        run_diff_per_game: 1.6,
        hits_per_game: 9.0,
        errors_per_game: 0.3,
        woba: 0.34,
        pitch_fip: 3.7,
        pitch_k_bb_pct: 0.17,
      },
      model_metrics: {},
    };
    const teamB: TeamStanding = {
      ...teamA,
      team_id: 133,
      abbr: "ATH",
      name: "Athletics",
      wins: 40,
      losses: 60,
      run_diff: -120,
      strength_rating: 0.4,
      proj_wins: 66,
      proj_losses: 96,
      div_prob: 0.0,
      playoff_prob: 0.05,
      ws_prob: 0.0,
      team_stats: {
        games_played: 100,
        win_pct: 0.4,
        runs_per_game: 3.8,
        runs_allowed_per_game: 5.4,
        run_diff_per_game: -1.6,
        hits_per_game: 7.8,
        errors_per_game: 0.7,
        woba: 0.29,
        pitch_fip: 4.7,
        pitch_k_bb_pct: 0.11,
      },
    };

    const avgs = computeLeagueAverages([teamA, teamB]);
    expect(avgs.record).toBeCloseTo(0.5, 6);
    expect(avgs.strength_rating).toBeCloseTo(0.5, 6);
    expect(avgs.proj_wins).toBeCloseTo(81, 6);
    expect(avgs.runs_per_game).toBeCloseTo(4.5, 6);
    expect(avgs.woba).toBeCloseTo(0.315, 6);
    expect(avgs.pitch_fip).toBeCloseTo(4.2, 6);
    expect(avgs.errors_per_game).toBeCloseTo(0.5, 6);

    const preseasonTeam: TeamStanding = {
      ...teamA,
      wins: 0,
      losses: 0,
      team_stats: {
        games_played: 0,
        win_pct: null,
        runs_per_game: null,
        runs_allowed_per_game: null,
        run_diff_per_game: null,
        hits_per_game: null,
        errors_per_game: null,
        woba: null,
        pitch_fip: null,
        pitch_k_bb_pct: null,
      },
    };
    const preAvgs = computeLeagueAverages([preseasonTeam]);
    expect(preAvgs.strength_rating).toBeCloseTo(0.6, 6);
    expect(preAvgs.woba).toBeNull();
    expect(preAvgs.pitch_fip).toBeNull();
  });
});

describe("SHARED_STAT_GROUPS defensive formatting", () => {
  it("renders '—' cleanly for preseason 0-0 and pre-V2 snapshots missing V2 fields", () => {
    const preV2Team = {
      team_id: 119,
      abbr: "LAD",
      name: "Los Angeles Dodgers",
      league: "NL",
      division: "NL West",
      wins: 0,
      losses: 0,
      run_diff: 0,
      elo: 1550,
      proj_wins: 95.2,
      proj_losses: 66.8,
      div_prob: 0.75,
      playoff_prob: 0.92,
      ws_prob: 0.16,
    } as unknown as TeamStanding;

    expect(getStrengthRating(preV2Team)).toBeNull();

    const batting = SHARED_STAT_GROUPS.find((g) => g.id === "batting")!;
    for (const metric of batting.metrics) {
      expect(metric.getValue(preV2Team)).toBeNull();
      expect(metric.format(preV2Team)).toBe("—");
    }

    const record = SHARED_STAT_GROUPS[0].metrics.find((m) => m.id === "record")!;
    expect(record.getValue(preV2Team)).toBeNull();
    expect(record.format(preV2Team)).toBe("0–0 (—)");
  });
});
