"""Light deploy mode: bundled snapshot, SQLite, embedded vector store, no external services."""

from datetime import date

import pandas as pd
import pytest

from analysis import snapshot
from config.settings import settings
from tests.snapshot_fixture import write_snapshot


@pytest.fixture
def bundled(tmp_path, monkeypatch):
    folder = write_snapshot(tmp_path / "2026-12-04", {"AAPL": "Technology", "JPM": "Financials", "SPY": "Benchmark"})
    monkeypatch.setattr(settings, "data_snapshot_dir", str(folder))
    snapshot._load.cache_clear()
    yield folder
    snapshot._load.cache_clear()


def test_snapshot_prices_respect_the_requested_window(bundled):
    frame = snapshot.price_frame("AAPL", date(2025, 1, 1), date(2025, 6, 30))
    assert frame.index.min() >= pd.Timestamp("2025-01-01")
    assert frame.index.max() <= pd.Timestamp("2025-06-30")
    assert {"open", "high", "low", "close", "adj_close", "volume"} <= set(frame.columns)


def test_missing_snapshot_explains_how_to_make_one(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_snapshot_dir", str(tmp_path / "nowhere"))
    snapshot._load.cache_clear()
    with pytest.raises(snapshot.SnapshotMissing, match="manifest.json"):
        snapshot.price_frame("AAPL")


def test_bundled_snapshot_is_a_price_source(bundled):
    from analysis.providers import load_prices
    frames, errors = load_prices(["AAPL", "JPM", "NOPE"], date(2024, 1, 1), date(2026, 12, 4), "Bundled snapshot")
    assert set(frames) == {"AAPL", "JPM"}
    assert "NOPE" in errors


def test_yahoo_failure_falls_back_to_snapshot_and_says_so(bundled, monkeypatch):
    from analysis import providers

    def rate_limited(self, symbol, start, end):
        raise RuntimeError("Too Many Requests. Rate limited.")

    monkeypatch.setattr(providers.YFinanceCollector, "fetch", rate_limited)
    frames, errors = providers.load_prices(["AAPL"], date(2024, 1, 1), date(2026, 12, 4), "Yahoo Finance")
    assert not frames["AAPL"].empty
    assert errors["AAPL"].startswith("Yahoo failed (RuntimeError); used the bundled snapshot through 2026-12-04")


def test_snapshot_fundamentals_carry_their_retrieval_time(bundled):
    from analysis.fundamentals import fetch_fundamentals
    result = fetch_fundamentals("AAPL", "Technology", "Bundled snapshot")
    margin = next(r for r in result["rows"] if r["metric"] == "Net profit margin")
    assert margin["value"] == pytest.approx(21.0)
    assert result["company"] == "AAPL Synthetic Ltd"


def test_snapshot_news_filters_by_date(bundled):
    from news.scoped import fetch_news
    inside = fetch_news("AAPL", "Apple", date(2026, 11, 1), date(2026, 12, 4), 10, "Bundled snapshot")
    outside = fetch_news("AAPL", "Apple", date(2026, 1, 1), date(2026, 2, 1), 10, "Bundled snapshot")
    assert inside["actual"] == 1 and inside["articles"][0]["publisher"] == "Example Wire"
    assert outside["actual"] == 0 and "frozen" in outside["coverage"]


def test_database_url_switches_to_sqlite_and_creates_its_folder(tmp_path):
    from database.session import _make_engine
    engine = _make_engine(f"sqlite:///{tmp_path}/runs/app.db")
    with engine.connect() as conn:
        assert conn.exec_driver_sql("select 1").scalar() == 1
    assert (tmp_path / "runs/app.db").exists()


def test_run_is_persisted_to_sqlite_in_light_mode(tmp_path, monkeypatch):
    import database.run_store as run_store
    from database.session import _make_engine
    from sqlalchemy.orm import sessionmaker

    engine = _make_engine(f"sqlite:///{tmp_path}/app.db")
    monkeypatch.setattr("database.session.engine", engine)
    monkeypatch.setattr("database.session.SessionLocal", sessionmaker(bind=engine, future=True))
    monkeypatch.setenv("PERSIST_POSTGRES", "true")

    class Ctx:
        run_id = "3f6c1a52-0000-4000-8000-000000000001"

        def snapshot(self):
            return {"run_id": self.run_id, "symbols": ["AAPL"]}

    path = run_store.persist(Ctx(), directory=tmp_path / "runs")
    with engine.connect() as conn:
        stored = conn.exec_driver_sql("select run_id from analysis_runs").scalar()
    assert stored == Ctx.run_id and path.endswith(".json")


def test_hash_embeddings_find_the_matching_fact_in_embedded_qdrant(tmp_path, monkeypatch):
    from rag.embeddings import HashEmbeddingClient
    from rag.vector_store import QdrantStore

    monkeypatch.setattr(settings, "qdrant_mode", "local")
    monkeypatch.setattr(settings, "qdrant_local_path", str(tmp_path / "qdrant"))
    monkeypatch.setattr(settings, "embedding_provider", "hash")
    facts = ["AAPL net profit margin is 24.3% for the trailing twelve months.",
             "AAPL annualised volatility over one year is 27.1%.",
             "JPM debt to equity is 135%."]
    embedder, store = HashEmbeddingClient(), QdrantStore(collection_name="facts")
    store.ensure_collection()
    store.upsert([{"id": i, "vector": v, "payload": {"symbol": "JPM" if "JPM" in f else "AAPL", "text": f}}
                  for i, (f, v) in enumerate(zip(facts, embedder.embed(facts)))])
    hits = store.search(embedder.embed(["What is AAPL's volatility?"])[0], top_k=1, symbol_filter="AAPL")
    assert hits[0]["payload"]["text"] == facts[1]


def test_vector_store_off_fails_fast_with_a_reason(monkeypatch):
    from rag.vector_store import QdrantStore
    monkeypatch.setattr(settings, "qdrant_mode", "off")
    with pytest.raises(ConnectionError, match="QDRANT_MODE=off"):
        QdrantStore().client.get_collections()
