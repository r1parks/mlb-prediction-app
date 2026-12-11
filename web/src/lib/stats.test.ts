import { describe, expect, it } from "vitest";
import type { TeamStanding } from "../types";
import {
  SHARED_STAT_GROUPS,
  computeMatchupHighlight,
  getStrengthRating,
} from "./stats";

function extractAlpha(bg: string | undefined): number {
  if (!bg) return 0;
  const match = bg.match(/rgba\(34,\s*197,\s*94,\s*([0-9.]+)\)/);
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
