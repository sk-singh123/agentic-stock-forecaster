from datetime import date, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from unittest.mock import patch

from database.models.price import PriceBar
from database.session import Base
from universe.builder import InsufficientCandidateDataError, UniverseBuilder

TEST_UNIVERSE = {
    "TestLand": {
        "Tech": ["TA1", "TA2", "TA3"],
        "Energy": ["EA1", "EA2"],
    }
}


def _db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)()


def _seed_flat_growth(db, symbol, n_days, daily_growth):
    start = date(2015, 1, 1)
    price = 100.0
    for i in range(n_days):
        d = start + timedelta(days=i)
        db.add(PriceBar(symbol=symbol, date=d, open=price, high=price, low=price, close=price, adj_close=price, volume=1_000_000, source="yfinance"))
        price *= (1 + daily_growth)
    db.commit()


# --- basic selection behavior --------------------------------------------

def test_selects_top_n_by_performance_within_each_sector():
    db = _db()
    with patch("config.market_universe.MARKET_UNIVERSE", TEST_UNIVERSE):
        # TA1 grows fastest, TA2 medium, TA3 slowest — all with 400 days (>1y)
        _seed_flat_growth(db, "TA1", 400, 0.003)
        _seed_flat_growth(db, "TA2", 400, 0.001)
        _seed_flat_growth(db, "TA3", 400, 0.0001)
        _seed_flat_growth(db, "EA1", 400, 0.002)
        _seed_flat_growth(db, "EA2", 400, 0.0005)

        result = UniverseBuilder(db).select_top_per_sector("TestLand", stocks_per_sector=1, windows_years=[1])

        assert result["selected"]["Tech"] == ["TA1"]  # fastest grower in Tech
        assert result["selected"]["Energy"] == ["EA1"]  # fastest grower in Energy
        assert set(result["flat_list"]) == {"TA1", "EA1"}


def test_per_sector_dict_gives_different_counts_per_sector():
    db = _db()
    with patch("config.market_universe.MARKET_UNIVERSE", TEST_UNIVERSE):
        for sym, growth in [("TA1", 0.003), ("TA2", 0.002), ("TA3", 0.001), ("EA1", 0.002), ("EA2", 0.001)]:
            _seed_flat_growth(db, sym, 400, growth)

        result = UniverseBuilder(db).select_top_per_sector(
            "TestLand", stocks_per_sector={"Tech": 2, "Energy": 1}, windows_years=[1]
        )
        assert len(result["selected"]["Tech"]) == 2
        assert len(result["selected"]["Energy"]) == 1


def test_sector_not_in_dict_is_excluded_entirely():
    db = _db()
    with patch("config.market_universe.MARKET_UNIVERSE", TEST_UNIVERSE):
        for sym in ["TA1", "TA2", "TA3", "EA1", "EA2"]:
            _seed_flat_growth(db, sym, 400, 0.001)

        result = UniverseBuilder(db).select_top_per_sector("TestLand", stocks_per_sector={"Tech": 2}, windows_years=[1])
        assert "Energy" not in result["selected"]
        assert set(result["flat_list"]).issubset({"TA1", "TA2", "TA3"})


# --- warnings for under-supplied sectors --------------------------------

def test_warns_when_fewer_candidates_scorable_than_requested():
    db = _db()
    with patch("config.market_universe.MARKET_UNIVERSE", TEST_UNIVERSE):
        # only ONE Tech candidate has enough history; the other two have none at all
        _seed_flat_growth(db, "TA1", 400, 0.002)
        # TA2, TA3 never seeded — zero price history
        _seed_flat_growth(db, "EA1", 400, 0.001)
        _seed_flat_growth(db, "EA2", 400, 0.001)

        result = UniverseBuilder(db).select_top_per_sector("TestLand", stocks_per_sector=3, windows_years=[1])
        assert any("Tech" in w for w in result["warnings"])
        assert result["selected"]["Tech"] == ["TA1"]  # got the one available, not padded with fakes


# --- error handling -----------------------------------------------------

def test_raises_when_nothing_scorable_at_all():
    db = _db()  # no price data seeded for anything
    with patch("config.market_universe.MARKET_UNIVERSE", TEST_UNIVERSE):
        with pytest.raises(InsufficientCandidateDataError):
            UniverseBuilder(db).select_top_per_sector("TestLand", stocks_per_sector=1, windows_years=[1])


def test_unknown_sector_raises():
    db = _db()
    with patch("config.market_universe.MARKET_UNIVERSE", TEST_UNIVERSE):
        with pytest.raises(ValueError, match="Unknown sector"):
            UniverseBuilder(db).select_top_per_sector("TestLand", stocks_per_sector=1, sectors=["NotARealSector"])


def test_unknown_country_raises():
    db = _db()
    with patch("config.market_universe.MARKET_UNIVERSE", TEST_UNIVERSE):
        with pytest.raises(ValueError, match="Unknown country"):
            UniverseBuilder(db).select_top_per_sector("Nowhereland", stocks_per_sector=1)


# --- scores are surfaced for every candidate, not just winners ------------

def test_scores_dict_includes_non_selected_candidates_too():
    db = _db()
    with patch("config.market_universe.MARKET_UNIVERSE", TEST_UNIVERSE):
        for sym, growth in [("TA1", 0.003), ("TA2", 0.002), ("TA3", 0.001), ("EA1", 0.001), ("EA2", 0.001)]:
            _seed_flat_growth(db, sym, 400, growth)

        result = UniverseBuilder(db).select_top_per_sector("TestLand", stocks_per_sector=1, windows_years=[1])
        # only TA1 and EA1/EA2's winner got selected, but ALL candidates should have a score recorded
        assert "TA2" in result["scores"]
        assert "TA3" in result["scores"]
        assert result["scores"]["TA1"]["composite_score"] > result["scores"]["TA3"]["composite_score"]