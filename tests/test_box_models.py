"""Unit tests for BoxscoreSrsPredictor and BullpenFipPredictor."""

from __future__ import annotations

import math

import pytest

from pipeline.ingest.boxscores import GameBoxscore
from pipeline.ingest.normalize import Game
from pipeline.model.box_srs import BoxscoreSrsParams, BoxscoreSrsPredictor
from pipeline.model.bullpen import BullpenFipParams, BullpenFipPredictor
from pipeline.model.ensemble import EnsemblePredictor
from pipeline.model.srs import SrsPredictor
from pipeline.model.starter import StarterPitcherPredictor


def _make_game(
    game_pk: int,
    *,
    season: int = 2024,
    date: str = "2024-04-01",
    home_id: int = 147,
    away_id: int = 110,
    home_runs: int = 5,
    away_runs: int = 3,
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
        home_runs=home_runs,
        away_runs=away_runs,
        home_hits=10,
        away_hits=6,
        home_errors=0,
        away_errors=0,
        innings=9,
        home_starter_id=1001,
        away_starter_id=2001,
    )


def _make_boxscore(
    game_pk: int,
    *,
    season: int = 2024,
    **overrides: int | None,
) -> GameBoxscore:
    kwargs: dict[str, int | None] = {
        "game_pk": game_pk,
        "season": season,
        "home_sp_id": 1001,
        "away_sp_id": 2001,
    }
    kwargs.update(overrides)
    for f in GameBoxscore.__dataclass_fields__:
        if f not in kwargs:
            kwargs[f] = 0
    return GameBoxscore(**kwargs)  # type: ignore[arg-type]


def test_boxscore_srs_ordering_symmetry_decay_and_guards() -> None:
    # Team 147 outplays 110 (home & away); 110 outplays 111 (home & away).
    # Notice even if 147 lost by runs on a fluke, box-srs judges purely on wOBA + TTO.
    games = [
        _make_game(1, date="2024-04-01", home_id=147, away_id=110, home_runs=2, away_runs=3),
        _make_game(2, date="2024-04-02", home_id=110, away_id=147, home_runs=3, away_runs=2),
        _make_game(3, date="2024-04-03", home_id=110, away_id=111, home_runs=4, away_runs=2),
        _make_game(4, date="2024-04-04", home_id=111, away_id=110, home_runs=2, away_runs=4),
    ]
    strong_home = dict(
        home_bat_pa=40, home_bat_ab=33, home_bat_h=12, home_bat_2b=3, home_bat_3b=0,
        home_bat_hr=3, home_bat_bb=6, home_bat_ibb=0, home_bat_hbp=1, home_bat_so=4, home_bat_sf=0,
    )
    strong_away = dict(
        away_bat_pa=40, away_bat_ab=33, away_bat_h=12, away_bat_2b=3, away_bat_3b=0,
        away_bat_hr=3, away_bat_bb=6, away_bat_ibb=0, away_bat_hbp=1, away_bat_so=4, away_bat_sf=0,
    )
    mid_home = dict(
        home_bat_pa=36, home_bat_ab=33, home_bat_h=7, home_bat_2b=1, home_bat_3b=0,
        home_bat_hr=1, home_bat_bb=3, home_bat_ibb=0, home_bat_hbp=0, home_bat_so=9, home_bat_sf=0,
    )
    mid_away = dict(
        away_bat_pa=36, away_bat_ab=33, away_bat_h=7, away_bat_2b=1, away_bat_3b=0,
        away_bat_hr=1, away_bat_bb=3, away_bat_ibb=0, away_bat_hbp=0, away_bat_so=9, away_bat_sf=0,
    )
    weak_home = dict(
        home_bat_pa=32, home_bat_ab=31, home_bat_h=4, home_bat_2b=0, home_bat_3b=0,
        home_bat_hr=0, home_bat_bb=1, home_bat_ibb=0, home_bat_hbp=0, home_bat_so=14, home_bat_sf=0,
    )
    weak_away = dict(
        away_bat_pa=32, away_bat_ab=31, away_bat_h=4, away_bat_2b=0, away_bat_3b=0,
        away_bat_hr=0, away_bat_bb=1, away_bat_ibb=0, away_bat_hbp=0, away_bat_so=14, away_bat_sf=0,
    )
    boxes = {
        1: _make_boxscore(1, **strong_home, **mid_away),
        2: _make_boxscore(2, **mid_home, **strong_away),
        3: _make_boxscore(3, **mid_home, **weak_away),
        4: _make_boxscore(4, **weak_home, **mid_away),
    }

    model = BoxscoreSrsPredictor(BoxscoreSrsParams(ridge_lambda=5.0), boxscores=boxes)
    # Untrained neutral game = 0.5 exactly
    assert math.isclose(model.predict_game(147, 111, ctx={"neutral_site": True}), 0.5, rel_tol=1e-9)

    model.fit(games)
    # Transitive SOS ordering: 147 > 110 > 111
    assert model.get_rating(147) > model.get_rating(110) > model.get_rating(111)
    assert model.predict_game(147, 111, ctx={"neutral_site": True}) > 0.60

    # Neutral site symmetry
    p1 = model.predict_game(147, 111, ctx={"neutral_site": True})
    p2 = model.predict_game(111, 147, ctx={"neutral_site": True})
    assert math.isclose(p1 + p2, 1.0, rel_tol=1e-9)

    # Idempotency
    r_before = model.get_rating(147)
    model.partial_fit(games)
    assert math.isclose(model.get_rating(147), r_before, rel_tol=1e-9)

    # Offseason carryover shrinks ratings cleanly toward 0
    model.partial_fit([], target_season=2025)
    assert abs(model.get_rating(147)) < abs(r_before)

    # Lookahead guard
    with pytest.raises(ValueError, match="Lookahead leakage"):
        model.partial_fit([_make_game(99, date="2024-05-01")], as_of_date="2024-05-01")


def test_bullpen_fip_ordering_symmetry_decay_and_ensemble() -> None:
    games = [
        _make_game(1, date="2024-04-01", home_id=147, away_id=110),
        _make_game(2, date="2024-04-03", home_id=147, away_id=110),
        _make_game(3, date="2024-04-05", home_id=147, away_id=110),
    ]
    # Home bullpen: dominant K%, low BB%, 0 HR; Away bullpen: low K%, high BB%, multiple HRs.
    boxes = {
        g.game_pk: _make_boxscore(
            g.game_pk,
            home_bp_bf=15, home_bp_so=9, home_bp_bb=0, home_bp_ibb=0, home_bp_hbp=0, home_bp_hr=0, home_bp_air_outs=2,
            away_bp_bf=18, away_bp_so=1, away_bp_bb=5, away_bp_ibb=0, away_bp_hbp=1, away_bp_hr=3, away_bp_air_outs=8,
            home_bat_pa=38, home_bat_ab=34, home_bat_h=10, home_bat_2b=2, home_bat_hr=2, home_bat_bb=4, home_bat_so=5,
            away_bat_pa=34, away_bat_ab=33, away_bat_h=6, away_bat_2b=1, away_bat_hr=0, away_bat_bb=1, away_bat_so=11,
            home_sp_bf=24, home_sp_so=8, home_sp_bb=1, home_sp_hr=0, home_sp_air_outs=5, home_sp_ground_outs=8,
            away_sp_bf=24, away_sp_so=3, away_sp_bb=4, away_sp_hr=2, away_sp_air_outs=8, away_sp_ground_outs=4,
        )
        for g in games
    }

    bp = BullpenFipPredictor(BullpenFipParams(prior_bf=100.0), boxscores=boxes)
    assert math.isclose(bp.predict_game(147, 110, ctx={"neutral_site": True}), 0.5, rel_tol=1e-9)

    bp.fit(games)
    assert bp.get_bullpen_rating(147) > 0.0
    assert bp.get_bullpen_rating(110) < 0.0

    p_h = bp.predict_game(147, 110, ctx={"season": 2024, "date": "2024-04-06", "neutral_site": True})
    p_a = bp.predict_game(110, 147, ctx={"season": 2024, "date": "2024-04-06", "neutral_site": True})
    assert p_h > 0.55
    assert math.isclose(p_h + p_a, 1.0, rel_tol=1e-9)

    # Pure prediction with future season/date should decay signal without mutating internal state
    p_later = bp.predict_game(147, 110, ctx={"season": 2026, "neutral_site": True})
    assert 0.5 < p_later < p_h
    p_h_again = bp.predict_game(147, 110, ctx={"season": 2024, "date": "2024-04-06", "neutral_site": True})
    assert math.isclose(p_h, p_h_again, rel_tol=1e-9)

    # Idempotency + lookahead guard
    r_before = bp.get_bullpen_rating(147)
    bp.partial_fit(games)
    assert math.isclose(bp.get_bullpen_rating(147), r_before, rel_tol=1e-9)
    with pytest.raises(ValueError, match="Lookahead leakage"):
        bp.partial_fit([_make_game(99, date="2024-04-10")], as_of_date="2024-04-10")

    # Full 4-model EnsemblePredictor forwards boxscores cleanly to box-srs, starter-fip, bullpen-fip
    ens = EnsemblePredictor([
        ("srs", SrsPredictor(), 0.42),
        ("box-srs", BoxscoreSrsPredictor(), 0.35),
        ("starter-fip", StarterPitcherPredictor(), 0.52),
        ("bullpen-fip", BullpenFipPredictor(), 0.13),
    ])
    ens.set_boxscores(boxes)
    ens.fit(games)
    p_ens = ens.predict_game(
        147, 110,
        ctx={"season": 2024, "date": "2024-04-06", "home_starter_id": 1001, "away_starter_id": 2001},
    )
    assert p_ens > 0.55


def test_production_ensemble_v2_and_incremental_boxscore_sync(tmp_path) -> None:
    from pipeline.ingest.base import MLBDataProvider
    from pipeline.ingest.boxscores import sync_season_boxscores
    from pipeline.model.production import get_production_predictor
    from pipeline.model.registry import get_predictor_factory
    from pipeline.storage import LocalStorage, archive_boxscores_key

    prod = get_production_predictor()
    assert prod.model_version == "ensemble-v2"
    assert [name for name, _, _ in prod._members] == ["srs", "box-srs", "starter-fip", "bullpen-fip"]

    reg_prod = get_predictor_factory("ensemble-v2")()
    assert reg_prod.model_version == "ensemble-v2"

    # Incremental sync_season_boxscores: fetches only missing game_pks on subsequent calls
    class _StubBoxProvider(MLBDataProvider):
        def __init__(self) -> None:
            self.fetched_pks: list[int] = []

        def fetch_teams(self, season: int) -> dict:
            return {"teams": []}

        def fetch_schedule(self, season: int, game_types=("R",)) -> dict:
            return {"dates": []}

        def fetch_standings(self, date: str, season: int | None = None) -> dict:
            return {"records": []}

        def fetch_boxscore(self, game_pk: int) -> dict:
            self.fetched_pks.append(game_pk)
            return {
                "teams": {
                    "home": {"teamStats": {"batting": {}, "pitching": {}, "fielding": {}}, "pitchers": [], "players": {}},
                    "away": {"teamStats": {"batting": {}, "pitching": {}, "fielding": {}}, "pitchers": [], "players": {}},
                }
            }

    storage = LocalStorage(tmp_path)
    prov = _StubBoxProvider()
    g1 = _make_game(101, date="2024-04-01")
    g2 = _make_game(102, date="2024-04-02")

    boxes1, n1 = sync_season_boxscores(2024, [g1], prov, storage, max_workers=1)
    assert n1 == 1 and set(boxes1.keys()) == {101}
    assert storage.exists(archive_boxscores_key(2024))

    boxes2, n2 = sync_season_boxscores(2024, [g1, g2], prov, storage, max_workers=1)
    assert n2 == 1 and set(boxes2.keys()) == {101, 102}
    assert prov.fetched_pks == [101, 102]

