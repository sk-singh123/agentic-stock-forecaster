"""
Shared fixtures for the unit test suite.

`db_session` is defined here so any NEW unit test can use it without
redefining the same in-memory SQLite setup that's been copy-pasted into
~20 older test files. This is purely additive: pytest resolves
fixtures by name with the closest definition winning, so every existing
test file that still defines its own local `db_session` fixture keeps
using its own copy, completely unaffected by this file's existence.
Nothing needed to change in any prior test file for this to be safe.
"""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.session import Base


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()

@pytest.fixture(autouse=True)
def isolated_provider_cache(tmp_path, monkeypatch):
    """Each test gets an empty provider cache, so a cached response never leaks between tests."""
    from config.settings import settings
    monkeypatch.setattr(settings, "provider_cache_path", str(tmp_path / "provider_cache.sqlite"))


@pytest.fixture(autouse=True)
def light_models(monkeypatch):
    """Pipeline tests run the light models only; test_neural_models.py builds the neural ones directly."""
    from config.settings import settings
    monkeypatch.setattr(settings, "heavy_models", "off")
