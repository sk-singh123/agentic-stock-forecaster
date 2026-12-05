"""
Shared fixtures for the unit test suite.

`db_session` is defined here so any NEW unit test can use it without
redefining the same in-memory SQLite setup that's been copy-pasted into
~20 test files since Phase 4. This is purely additive: pytest resolves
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