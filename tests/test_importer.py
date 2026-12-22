import json
from pathlib import Path
from typing import Any

import psycopg
import pytest

from adeval.corpus.importer import import_corpus
from tests.factories import raw_ad

LABEL = {"model": "teacher", "schema_version": "0.2", "label_reason": "human_good"}


def write(path: Path, rows: list[Any]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), "utf-8")


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    write(
        tmp_path / "corpus.jsonl",
        [
            raw_ad("2", page_name="Ново име", start_date="2026-01-05", run_duration_days=6),
            raw_ad("1", page_name="Старо име"),
            raw_ad("3", page_id="200", display_format="DPA"),
        ],
    )
    write(
        tmp_path / "labels-v2.jsonl",
        [
            LABEL | {"ad_archive_id": "1", "image_path": "/x/1.jpg"},
            LABEL | {"ad_archive_id": "999"},
            LABEL | {"ad_archive_id": "2", "error": "timeout"},
        ],
    )
    write(
        tmp_path / "verdicts.jsonl",
        [
            {"ad_archive_id": "1", "verdict": "bad"},
            {"ad_archive_id": "1", "verdict": "good"},
            {"ad_archive_id": "2", "verdict": "maybe"},
            {"ad_archive_id": "999", "verdict": "good"},
        ],
    )
    return tmp_path


def dump(conn: psycopg.Connection) -> list[list[tuple[Any, ...]]]:
    tables = ["advertisers", "ads", "teacher_labels", "human_verdicts", "import_issues"]
    return [conn.execute(f"SELECT * FROM {t} ORDER BY 1, 2, 3".encode()).fetchall() for t in tables]


def test_import(conn: psycopg.Connection, raw_dir: Path) -> None:
    report = import_corpus(conn, raw_dir)
    assert report.rows == {"advertisers": 2, "ads": 3, "teacher_labels": 1, "human_verdicts": 1}
    assert {(i.source, i.check) for i in report.issues} == {
        ("labels-v2.jsonl", "unknown_ad"),
        ("labels-v2.jsonl", "failed_label"),
        ("verdicts.jsonl", "changed_verdict"),
        ("verdicts.jsonl", "invalid_verdict"),
        ("verdicts.jsonl", "unknown_ad"),
    }
    name = conn.execute("SELECT page_name FROM advertisers WHERE page_id = '100'").fetchone()
    assert name == ("Ново име",)
    designed = conn.execute("SELECT designed_static FROM ads ORDER BY ad_id").fetchall()
    assert designed == [(True,), (True,), (False,)]
    assert conn.execute("SELECT verdict FROM human_verdicts").fetchall() == [("good",)]


def test_second_import_changes_nothing(conn: psycopg.Connection, raw_dir: Path) -> None:
    import_corpus(conn, raw_dir)
    before = dump(conn)
    import_corpus(conn, raw_dir)
    assert dump(conn) == before


def test_hostile_text_is_stored_as_text(conn: psycopg.Connection, tmp_path: Path) -> None:
    text = "'); DROP TABLE ads; -- <script>"
    write(tmp_path / "corpus.jsonl", [raw_ad(ad_text=text)])
    write(tmp_path / "labels-v2.jsonl", [])
    write(tmp_path / "verdicts.jsonl", [])
    import_corpus(conn, tmp_path)
    assert conn.execute("SELECT ad_text FROM ads").fetchall() == [(text,)]
