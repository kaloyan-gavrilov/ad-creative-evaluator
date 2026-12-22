import json
from typing import Any

import pytest

from adeval.corpus.quality import parse_ads
from tests.factories import raw_ad


def checks(*rows: Any) -> tuple[int, list[tuple[str, str]]]:
    ads, issues = parse_ads(enumerate(rows, start=1), "test")
    return len(ads), [(i.severity, i.check) for i in issues]


def test_clean_row_has_no_issues() -> None:
    assert checks(raw_ad()) == (1, [])


@pytest.mark.parametrize(
    "changes",
    [
        {"ad_archive_id": "12; DROP TABLE ads"},
        {"ad_archive_id": ""},
        {"page_name": ""},
        {"page_like_count": -1},
        {"country": "Bulgaria"},
        {"start_date": "yesterday"},
        {"image_w": 0},
        {"ad_text": None},
    ],
)
def test_invalid_field_drops_the_row(changes: dict[str, Any]) -> None:
    assert checks(raw_ad(**changes)) == (0, [("error", "invalid_field")])


@pytest.mark.parametrize("row", [None, [], "text", 5])
def test_row_that_is_not_an_object(row: Any) -> None:
    assert checks(row) == (0, [("error", "invalid_field")])


def test_broken_json_line() -> None:
    assert checks(json.JSONDecodeError("bad", "{", 1)) == (0, [("error", "invalid_json")])


def test_second_row_with_same_id_is_dropped() -> None:
    assert checks(raw_ad("1"), raw_ad("1")) == (1, [("error", "duplicate_id")])


def test_end_before_start_is_dropped() -> None:
    assert checks(raw_ad(end_date="2025-12-31")) == (0, [("error", "ends_before_start")])


@pytest.mark.parametrize(
    ("changes", "check"),
    [
        ({"ad_text": " \n"}, "empty_text"),
        ({"ad_text": "Вземи {{product.name}}"}, "unfilled_template"),
        ({"link_url": None}, "missing_link"),
        ({"cta_type": None}, "missing_cta"),
        ({"run_duration_days": 3}, "duration_mismatch"),
        ({"image_h": 90}, "tiny_image"),
    ],
)
def test_warning_keeps_the_row(changes: dict[str, Any], check: str) -> None:
    assert checks(raw_ad(**changes)) == (1, [("warning", check)])
