"""Unit tests for StarterPitcherPredictor and boxscore forwarding through EnsemblePredictor."""

from __future__ import annotations

import math

import pytest

from pipeline.ingest.boxscores import GameBoxscore
from pipeline.ingest.normalize import Game
from pipeline.model.ensemble import EnsemblePredictor
from pipeline.model.srs import SrsPredictor
from pipeline.model.starter import StarterPitcherParams, StarterPitcherPredictor


def _make_game(
    game_pk: int,
    *,
    season: int = 2024,
    date: str = "2024-04-01",
    home_id: int = 147,
    away_id: int = 110,
    home_sp: int | None = 1001,
    away_sp: int | None = 2001,
) -> Game:
    return Game(
        game_pk=game_pk,
        season=season,
        date=date,
        completion_date=date,
        game_datetime=f"{date}T23:05:00Z",
        start_time_tbd=False,
        game_number=1,
        game_type="R",
        series_description="Regular Season",
        venue_id=3313,
        home_team_id=home_id,
        away_team_id=away_id,
        status="final",
        home_runs=4,
        away_runs=3,
        home_hits=8,
        away_hits=7,
        home_errors=0,
        away_errors=0,
        innings=9,
        home_starter_id=home_sp,
        away_starter_id=away_sp,
    )


def _make_boxscore(
    game_pk: int,
    *,
    season: int = 2024,
    home_sp: int = 1001,
    home_bf: int = 27,
    home_so: int = 10,
    home_bb: int = 1,
    home_hr: int = 0,
    home_ao: int = 4,
    home_go: int = 10,
    away_sp: int = 2001,
    away_bf: int = 27,
    away_so: int = 2,
    away_bb: int = 5,
    away_hr: int = 3,
    away_ao: int = 10,
    away_go: int = 4,
) -> GameBoxscore:
    kwargs: dict[str, int | None] = {
        "game_pk": game_pk,
        "season": season,
        "home_sp_id": home_sp,
        "home_sp_bf": home_bf,
        "home_sp_so": home_so,
        "home_sp_bb": home_bb,
        "home_sp_hr": home_hr,
        "home_sp_air_outs": home_ao,
        "home_sp_ground_outs": home_go,
        "away_sp_id": away_sp,
        "away_sp_bf": away_bf,
        "away_sp_so": away_so,
        "away_sp_bb": away_bb,
        "away_sp_hr": away_hr,
        "away_sp_air_outs": away_ao,
        "away_sp_ground_outs": away_go,
    }
    # Fill remaining int fields with 0.
    for f in GameBoxscore.__dataclass_fields__:
        if f not in kwargs:
            kwargs[f] = 0
    return GameBoxscore(**kwargs)  # type: ignore[arg-type]


def test_starter_pitcher_model_ace_vs_struggling_fallback_and_guards() -> None:
    games = [
        _make_game(1, date="2024-04-01", home_sp=1001, away_sp=2001),
        _make_game(2, date="2024-04-06", home_sp=1001, away_sp=2001),
        _make_game(3, date="2024-04-11", home_sp=1001, away_sp=2001),
    ]
    boxes = {
        g.game_pk: _make_boxscore(g.game_pk, home_sp=1001, away_sp=2001)
        for g in games
    }

    model = StarterPitcherPredictor(StarterPitcherParams(), boxscores=boxes)
    # Before training: unseen rookies shrink cleanly to league average (neutral = 0.5).
    assert math.isclose(
        model.predict_game(147, 110, ctx={"home_starter_id": 1001, "away_starter_id": 2001, "neutral_site": True}),
        0.5,
        rel_tol=1e-9,
    )

    model.fit(games)
    # Ace (high K, low BB, 0 HR, high GB) strictly outrates struggling starter.
    assert model.get_pitcher_rating(1001) > 0.0
    assert model.get_pitcher_rating(2001) < 0.0
    p_ace_home = model.predict_game(147, 110, ctx={"home_starter_id": 1001, "away_starter_id": 2001, "season": 2024})
    p_ace_away = model.predict_game(110, 147, ctx={"home_starter_id": 2001, "away_starter_id": 1001, "season": 2024})
    assert p_ace_home > 0.55
    assert p_ace_away < 0.50

    # Neutral site symmetry.
    p_n1 = model.predict_game(147, 110, ctx={"home_starter_id": 1001, "away_starter_id": 2001, "neutral_site": True})
    p_n2 = model.predict_game(110, 147, ctx={"home_starter_id": 2001, "away_starter_id": 1001, "neutral_site": True})
    assert math.isclose(p_n1 + p_n2, 1.0, rel_tol=1e-9)

    # Fallback when starter IDs are None (future MC games) uses team rotation average cleanly!
    p_fallback = model.predict_game(147, 110, ctx={"season": 2024, "neutral_site": True})
    assert p_fallback > 0.55

    # Idempotency + lookahead guard.
    r_before = model.get_pitcher_rating(1001)
    model.partial_fit(games)
    assert math.isclose(model.get_pitcher_rating(1001), r_before, rel_tol=1e-9)
    with pytest.raises(ValueError, match="Lookahead leakage"):
        model.partial_fit([_make_game(99, date="2024-04-20")], as_of_date="2024-04-20")

    # EnsemblePredictor.set_boxscores forwards cleanly to StarterPitcherPredictor member.
    ens = EnsemblePredictor([("srs", SrsPredictor(), 0.7), ("starter-fip", StarterPitcherPredictor(), 0.5)])
    ens.set_boxscores(boxes)
    ens.fit(games)
    assert ens.predict_game(147, 110, ctx={"home_starter_id": 1001, "away_starter_id": 2001}) > 0.55
