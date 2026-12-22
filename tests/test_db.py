import psycopg
import pytest

from adeval.db import connect, migrate


def test_migrate_is_idempotent(conn: psycopg.Connection) -> None:
    assert migrate(conn) == []


def test_run_cannot_end_before_it_starts(conn: psycopg.Connection) -> None:
    conn.execute("INSERT INTO advertisers VALUES ('1', NULL, 'A', 0, '{}')")
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            """INSERT INTO ads VALUES ('10', '1', 's', 'BG', 'x', 'IMAGE', true,
               '2026-02-01', '2026-01-01', true, '', '', NULL, NULL, 'a.jpg', 1, 1)"""
        )


def test_connect_explains_missing_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        connect()
