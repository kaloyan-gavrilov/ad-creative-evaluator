"""Load the two Foreplay pulls into Postgres. Running it twice gives the same database.

december  written by `adeval pull-foreplay`: ads.jsonl and images/
november  the earlier research: data/brands/<slug>/ and media/. Twelve brands also have a
          Spyder snapshot, which lists every ad that was running that day.
"""

import json
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import psycopg
from pydantic import ValidationError

from adeval.corpus.importer import ImportReport
from adeval.corpus.quality import Issue
from adeval.corpus.records import ForeplayAd, read_jsonl

Contributor = Literal["author", "cofounder"]
Curation = Literal["kept", "duplicate", "rejected"]
CURATION: dict[str, Curation] = {"dup": "duplicate", "reject": "rejected"}


@dataclass(frozen=True)
class Entry:
    """One ad with what the pull knows about it."""

    record: str
    ad: Any
    page_id: str
    brand: str
    category: str
    pulled_at: str
    slices: list[str]
    image: Path | None
    contributor: Contributor = "author"
    curation: Curation | None = None


def read_december(folder: Path) -> Iterator[Entry]:
    for number, row in read_jsonl(folder / "ads.jsonl"):
        brand = row["brand"]
        yield Entry(
            record=f"line {number}",
            ad=row["ad"],
            page_id=page_key(brand["page_id"], brand["foreplay_id"]),
            brand=brand["name"],
            category=brand["category"],
            pulled_at=row["pulled_at"],
            slices=row["slices"],
            image=folder / "images" / row["image_file"] if row["image_file"] else None,
        )


def read_november(folder: Path) -> Iterator[Entry]:
    images = {path.stem: path for path in (folder / "media").iterdir() if path.is_file()}
    for brand_file in sorted(folder.glob("data/brands/*/brand.json")):
        brand = json.loads(brand_file.read_text("utf-8"))
        contributor: Contributor = "author" if brand["owner"] == "kaloyan" else "cofounder"
        page_id = page_key(brand.get("pageId"), brand["foreplayId"])
        seen = set()
        for name in ("ads.jsonl", "excluded.jsonl"):
            path = brand_file.with_name(name)
            if not path.exists():
                continue
            for number, ad in read_jsonl(path):
                seen.add(ad["ad_id"])
                status = (ad.get("_excluded") or {}).get("status")
                yield Entry(
                    record=f"{brand['slug']}/{name} line {number}",
                    ad=ad,
                    page_id=page_id,
                    brand=brand["name"],
                    category=brand["industry"],
                    pulled_at=ad["_pull"]["at"],
                    slices=ad.get("_seen") or [ad["_pull"]["step"]],
                    image=images.get(ad["id"]),
                    contributor=contributor,
                    curation=CURATION[status] if status else "kept",
                )
        for path in sorted(brand_file.parent.glob("spyder/*.jsonl")):
            for number, ad in read_jsonl(path):
                # The snapshot also lists videos and catalogue ads, which have no saved image.
                if ad.get("format") != "image" or ad["ad_id"] in seen:
                    continue
                seen.add(ad["ad_id"])
                yield Entry(
                    record=f"{brand['slug']}/spyder/{path.name} line {number}",
                    ad=ad
                    | {
                        "display_format": ad["format"],
                        "live": True,
                        "running_duration": {"days": ad["days"]},
                    },
                    page_id=page_id,
                    brand=brand["name"],
                    category=brand["industry"],
                    pulled_at=path.stem,
                    slices=["spyder"],
                    image=images.get(ad["id"]),
                    contributor=contributor,
                )


PULLS: dict[str, Callable[[Path], Iterator[Entry]]] = {
    "november": read_november,
    "december": read_december,
}


def page_key(page_id: str | None, foreplay_id: str) -> str:
    """The Meta page id, or the Foreplay brand id for the few brands without one."""
    return page_id or f"foreplay:{foreplay_id}"


def last_seen(ad: ForeplayAd, start: date, pulled: date) -> date:
    """End date of a stopped ad. A running ad was last seen on the day of the pull."""
    return pulled if ad.live else start + timedelta(days=ad.running_duration.days)


def import_foreplay(
    conn: psycopg.Connection, pull: str, folder: Path, image_root: Path
) -> ImportReport:
    source = f"foreplay_{pull}"
    issues: list[Issue] = []
    pages: dict[str, tuple[str, str, list[str]]] = {}
    rows: dict[str, tuple[object, ...]] = {}
    for entry in PULLS[pull](folder):
        try:
            ad = ForeplayAd.model_validate(entry.ad)
        except ValidationError as error:
            fields = ", ".join(str(e["loc"][0]) if e["loc"] else "row" for e in error.errors())
            issues.append(Issue(source, entry.record, "invalid_field", "error", fields))
            continue
        start = datetime.fromtimestamp(ad.started_running / 1000, UTC).date()
        pulled = datetime.fromisoformat(entry.pulled_at).date()
        end = last_seen(ad, start, pulled)
        problem = None
        if entry.image is None:
            problem = "missing_image"
        elif ad.ad_id in rows:
            problem = "duplicate_id"
        elif not start <= end <= pulled:
            problem = "impossible_dates"
        if entry.image is None or problem:
            issues.append(Issue(source, entry.record, problem or "", "error", ad.ad_id))
            continue
        pages.setdefault(entry.page_id, (entry.page_id, entry.brand, [entry.category]))
        rows[ad.ad_id] = (
            ad.ad_id,
            entry.page_id,
            source,
            ad.display_format.upper(),
            entry.curation != "rejected",
            start,
            end,
            ad.live,
            ad.description or "",
            ad.headline or "",
            ad.cta_type,
            ad.link_url,
            os.path.relpath(entry.image, image_root),
            entry.contributor,
            entry.slices,
            entry.curation,
        )
    with conn.transaction(), conn.cursor() as cur:
        known = {
            row[0] for row in cur.execute("SELECT ad_id FROM ads WHERE source <> %s", [source])
        }
        for ad_id in sorted(known & rows.keys()):
            issues.append(Issue(source, ad_id, "in_other_source", "warning", "first import kept"))
            del rows[ad_id]
        # A page of the Meta corpus keeps its own row, which also has the page likes.
        cur.executemany(
            """INSERT INTO advertisers (page_id, page_name, categories) VALUES (%s, %s, %s)
               ON CONFLICT (page_id) DO NOTHING""",
            list(pages.values()),
        )
        cur.executemany(
            """INSERT INTO ads (ad_id, page_id, source, display_format, designed_static, start_date,
                   last_seen_date, is_active, ad_text, ad_title, cta_type, link_url, image_file,
                   contributor, pull_slices, curation)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (ad_id) DO UPDATE SET designed_static = excluded.designed_static,
                   last_seen_date = excluded.last_seen_date, is_active = excluded.is_active,
                   image_file = excluded.image_file, curation = excluded.curation""",
            list(rows.values()),
        )
        cur.execute("DELETE FROM import_issues WHERE source = %s", (source,))
        cur.executemany(
            "INSERT INTO import_issues VALUES (%s, %s, %s, %s, %s)",
            [(i.source, i.record, i.check, i.severity, i.detail) for i in issues],
        )
    return ImportReport({"advertisers": len(pages), "ads": len(rows)}, issues)
