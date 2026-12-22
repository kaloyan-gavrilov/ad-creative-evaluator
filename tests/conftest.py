import os
from collections.abc import Iterator

import psycopg
import pytest

from adeval.db import migrate


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A freshly migrated database. Everything in TEST_DATABASE_URL is wiped each time."""
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    with psycopg.connect(url, autocommit=True) as c:
        c.execute("DROP SCHEMA public CASCADE")
        c.execute("CREATE SCHEMA public")
        migrate(c)
        yield c
