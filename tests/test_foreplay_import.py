import json
from pathlib import Path
from typing import Any

import psycopg
import pytest

from adeval.corpus.foreplay_import import import_foreplay

DAY = 86_400_000
JAN_1 = 1_767_225_600_000 + 8 * 3_600_000  # midnight in California, where Meta dates start


def ad(ad_id: str, **changes: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": f"fp{ad_id}",
        "ad_id": ad_id,
        "display_format": "image",
        "live": False,
        "started_running": JAN_1,
        "running_duration": {"days": 5},
        "description": "Text",
        "headline": None,
        "cta_type": "SHOP_NOW",
        "link_url": None,
    }
    return row | changes


def write_lines(path: Path, rows: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows), "utf-8")


def december_row(content: dict[str, Any], image: str | None) -> dict[str, Any]:
    brand = {"name": "Acme", "category": "Cars", "foreplay_id": "abc", "page_id": "100"}
    return {
        "source": "foreplay",
        "pulled_at": "2026-01-20T10:00:00+00:00",
        "slices": ["ended_longest"],
        "brand": brand,
        "ad": content,
        "image_file": image,
    }


@pytest.fixture
def december(tmp_path: Path) -> Path:
    write_lines(
        tmp_path / "december" / "ads.jsonl",
        [
            december_row(ad("1"), "1.jpg"),
            december_row(ad("2", live=True), "2.jpg"),
            december_row(ad("3"), None),
            december_row(ad("x"), "x.jpg"),
            december_row(ad("4", running_duration={"days": 90}), "4.jpg"),
            december_row(ad("1"), "1.jpg"),
        ],
    )
    return tmp_path / "december"


@pytest.fixture
def november(tmp_path: Path) -> Path:
    root = tmp_path / "november"
    for slug, owner, page in (("mine", "kaloyan", "200"), ("theirs", "someone", None)):
        folder = root / "data" / "brands" / slug
        base = len(slug) * 10
        pulled = {"_pull": {"at": "2026-01-20T10:00:00Z"}, "_seen": ["live_longest"]}
        write_lines(folder / "ads.jsonl", [ad(str(base)) | pulled])
        brand: dict[str, Any] = {"slug": slug, "name": slug, "industry": "food", "owner": owner}
        brand |= {"pageId": page, "foreplayId": f"f-{slug}"}
        (folder / "brand.json").write_text(json.dumps(brand))
        rejected = [ad(str(base + 1)) | pulled | {"_excluded": {"status": "reject"}}]
        write_lines(folder / "excluded.jsonl", rejected)
        for ad_id in (base, base + 1):
            (root / "media").mkdir(exist_ok=True)
            (root / "media" / f"fp{ad_id}.png").touch()
    return root


def test_december(conn: psycopg.Connection, december: Path, tmp_path: Path) -> None:
    report = import_foreplay(conn, "december", december, tmp_path / "images")
    assert sorted(i.check for i in report.issues) == [
        "duplicate_id",
        "impossible_dates",
        "invalid_field",
        "missing_image",
    ]
    rows = conn.execute(
        """SELECT ad_id, start_date::text, last_seen_date::text, image_file, contributor, country
           FROM ads ORDER BY ad_id"""
    ).fetchall()
    assert rows == [
        ("1", "2026-01-01", "2026-01-06", "../december/images/1.jpg", "author", None),
        ("2", "2026-01-01", "2026-01-20", "../december/images/2.jpg", "author", None),
    ]


def test_november_marks_contributor_and_rejected_ads(
    conn: psycopg.Connection, november: Path, tmp_path: Path
) -> None:
    import_foreplay(conn, "november", november, tmp_path / "images")
    rows = conn.execute(
        "SELECT ad_id, page_id, contributor, curation, designed_static FROM ads ORDER BY ad_id"
    ).fetchall()
    assert rows == [
        ("40", "200", "author", "kept", True),
        ("41", "200", "author", "rejected", False),
        ("60", "foreplay:f-theirs", "cofounder", "kept", True),
        ("61", "foreplay:f-theirs", "cofounder", "rejected", False),
    ]


def test_november_adds_new_spyder_images(
    conn: psycopg.Connection, november: Path, tmp_path: Path
) -> None:
    base = {k: v for k, v in ad("40").items() if k not in ("live", "running_duration")}
    snapshot = [
        base | {"format": "image", "days": 5},
        base | {"id": "fp70", "ad_id": "70", "format": "image", "days": 5},
        base | {"id": "fp71", "ad_id": "71", "format": "video", "days": 5},
    ]
    write_lines(november / "data/brands/mine/spyder/2026-01-20.jsonl", snapshot)
    (november / "media" / "fp70.png").touch()
    assert import_foreplay(conn, "november", november, tmp_path / "images").issues == []
    rows = conn.execute(
        """SELECT ad_id, is_active, last_seen_date::text, pull_slices, curation FROM ads
           WHERE ad_id IN ('40', '70', '71') ORDER BY ad_id"""
    ).fetchall()
    assert rows == [
        ("40", False, "2026-01-06", ["live_longest"], "kept"),
        ("70", True, "2026-01-20", ["spyder"], None),
    ]


def test_second_import_changes_nothing(
    conn: psycopg.Connection, december: Path, tmp_path: Path
) -> None:
    def dump() -> list[Any]:
        return [
            conn.execute(f"SELECT * FROM {t} ORDER BY 1, 2, 3".encode()).fetchall()
            for t in ("ads", "advertisers", "import_issues")
        ]

    import_foreplay(conn, "december", december, tmp_path)
    before = dump()
    import_foreplay(conn, "december", december, tmp_path)
    assert dump() == before


def test_ad_and_page_of_another_source_are_kept(
    conn: psycopg.Connection, december: Path, tmp_path: Path
) -> None:
    conn.execute("INSERT INTO advertisers VALUES ('100', NULL, 'Acme BG', 7, '{}')")
    conn.execute(
        """INSERT INTO ads VALUES ('1', '100', 'meta', 'BG', 'x', 'IMAGE', true, '2026-01-01',
           '2026-01-02', true, '', '', NULL, NULL, '1.jpg', 40, 30)"""
    )
    report = import_foreplay(conn, "december", december, tmp_path)
    assert "in_other_source" in {i.check for i in report.issues}
    assert conn.execute("SELECT source FROM ads WHERE ad_id = '1'").fetchone() == ("meta",)
    assert conn.execute("SELECT page_name, page_likes FROM advertisers").fetchall() == [
        ("Acme BG", 7)
    ]
