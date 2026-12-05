"""
Fixtures for integration tests: these hit REAL Postgres/Qdrant/Ollama —
no SQLite, no fakes, no dependency injection standing in for the network.
Every fixture here SKIPS (not fails) when its service isn't reachable, so
`pytest -m integration` degrades gracefully on a machine where only some
services happen to be running, rather than reporting false-negative failures.
"""

import pytest


@pytest.fixture(scope="session")
def live_db():
    from sqlalchemy import text

    from database.session import SessionLocal

    session = SessionLocal()
    try:
        session.execute(text("SELECT 1"))
    except Exception:
        pytest.skip("Postgres not reachable — start it with `make up-full` to run this test")
    yield session
    session.close()


@pytest.fixture(scope="session")
def live_qdrant():
    from rag.vector_store import QdrantStore

    store = QdrantStore()
    try:
        store.client.get_collections()
    except Exception:
        pytest.skip("Qdrant not reachable — start it with `make up-full` to run this test")
    return store


@pytest.fixture(scope="session")
def live_ollama():
    from config.settings import settings

    try:
        import ollama

        client = ollama.Client(host=settings.ollama_host)
        client.list()
    except Exception:
        pytest.skip("Ollama not reachable — start it locally to run this test")
    return client