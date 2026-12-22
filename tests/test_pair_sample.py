import json
import math
from pathlib import Path

import psycopg
import pytest
from PIL import Image

from adeval.pair_sample import (
    Pair,
    build_label_page,
    draw_sample,
    interval,
    load_answers,
    load_sample,
    save_sample,
    score,
)

SAMPLE = [Pair("1", "2", "x", 3.0), Pair("3", "4", "x", 3.0), Pair("5", "6", "y", 1.0)]


def test_score_is_weighted() -> None:
    answers = {("1", "2"): True, ("3", "4"): False, ("5", "6"): True}
    predicted = {"1": "a", "2": "a", "3": "b", "4": "b", "5": "c", "6": "d"}
    result = score(SAMPLE, answers, predicted)
    assert result.precision == pytest.approx(3 / 6)
    assert result.recall == pytest.approx(3 / 4)


def test_score_without_answers_is_nan() -> None:
    result = score(SAMPLE, {}, {})
    assert math.isnan(result.precision) and math.isnan(result.recall)


def test_interval_contains_the_score() -> None:
    sample = [Pair(f"{i}", f"{i}b", "x", 1.0) for i in range(40)]
    answers = {(p.a, p.b): i % 4 != 0 for i, p in enumerate(sample)}
    predicted = {ad: p.a for p in sample for ad in (p.a, p.b)}
    low, high = interval(sample, answers, predicted, rounds=300)
    assert low.precision < 0.75 < high.precision


def test_unsure_is_not_an_answer(tmp_path: Path) -> None:
    rows = [{"a": "1", "b": "2", "answer": "unsure"}, {"a": "3", "b": "4", "answer": "same"}]
    (tmp_path / "a.json").write_text(json.dumps(rows))
    assert load_answers(tmp_path / "a.json") == {("3", "4"): True}


def add_ad(conn: psycopg.Connection, ad_id: str, sha256: str, text: str = "") -> None:
    conn.execute(
        """INSERT INTO ads VALUES (%s, '1', 'meta_ad_library_apify', 'BG', 'x', 'IMAGE', true,
           '2026-01-01', '2026-01-02', true, %s, '', NULL, NULL, 'a.jpg', 1, 1, %s)""",
        (ad_id, text, sha256),
    )
    for method in ("baseline", "v1"):
        conn.execute("INSERT INTO campaign_members VALUES (%s, %s, '10')", (method, ad_id))


def test_sample_skips_identical_images_and_is_repeatable(
    conn: psycopg.Connection, tmp_path: Path
) -> None:
    conn.execute("INSERT INTO advertisers VALUES ('1', NULL, 'A', 0, '{}')")
    add_ad(conn, "10", "x")
    add_ad(conn, "11", "x")
    assert draw_sample(conn) == []
    add_ad(conn, "12", "y")
    sample = draw_sample(conn)
    assert len(sample) == 1 and sample[0].b == "12"
    assert draw_sample(conn) == sample
    save_sample(sample, tmp_path / "s.json")
    assert load_sample(tmp_path / "s.json") == sample


def test_label_page_escapes_ad_text_and_hides_predictions(
    conn: psycopg.Connection, tmp_path: Path
) -> None:
    conn.execute("INSERT INTO advertisers VALUES ('1', NULL, 'A', 0, '{}')")
    add_ad(conn, "10", "x", "</script><script>alert(1)</script>")
    add_ad(conn, "11", "y")
    Image.new("RGB", (900, 900)).save(tmp_path / "a.jpg")
    page = build_label_page(conn, [Pair("10", "11", "secret-stratum", 1.0)], tmp_path)
    assert "alert(1)</script>" not in page
    assert "secret-stratum" not in page
