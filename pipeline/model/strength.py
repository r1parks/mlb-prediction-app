"""Model-agnostic round-robin Strength Rating computation.

Evaluates any `Predictor` across all `N * (N - 1)` ordered home/away matchups
among the N active MLB clubs (for 30 teams: 870 matchups; 58 games per club =
29 home + 29 road, excluding self-matchups).

Each club's Strength Rating is the simple mean of its predicted win probability
across those 58 games (expressed in `(0, 1)`, where `0.500` is exact league
average). Starter IDs are intentionally omitted from `ctx` so pitching-aware
models (such as `ensemble-v2`) evaluate each club using its overall rotation
average rather than a single day's probable pitcher.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pipeline.model.base import Predictor


def compute_strength_ratings(
    team_ids: Sequence[int],
    predictor: Predictor,
    *,
    season: int | None = None,
    as_of_date: str | None = None,
) -> dict[int, float]:
    """Return `{team_id: strength_rating}` across a balanced round-robin schedule.

    Mathematical guarantee: because every ordered `(home, away)` pair awards
    `p` to `home` and `1 - p` to `away`, the mean Strength Rating across all
    clubs is identically `0.5` for any predictor.
    """
    unique_ids = sorted(set(int(tid) for tid in team_ids))
    n = len(unique_ids)
    if n < 2:
        raise ValueError(f"compute_strength_ratings requires at least 2 unique teams, got {n}")

    ctx: dict[str, Any] = {}
    if season is not None:
        ctx["season"] = int(season)
    if as_of_date is not None:
        ctx["date"] = str(as_of_date)
    call_ctx: dict[str, Any] | None = ctx if ctx else None

    win_sum: dict[int, float] = {tid: 0.0 for tid in unique_ids}
    games_per_team = float(2 * (n - 1))

    for h_id in unique_ids:
        for a_id in unique_ids:
            if h_id == a_id:
                continue
            p_home = float(predictor.predict_game(h_id, a_id, ctx=call_ctx))
            win_sum[h_id] += p_home
            win_sum[a_id] += 1.0 - p_home

    return {tid: win_sum[tid] / games_per_team for tid in unique_ids}
