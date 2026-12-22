"""Load the raw corpus files into Postgres. Running it twice gives the same database."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from adeval.corpus.quality import Issue, parse_ads
from adeval.corpus.records import RawAd, RawVerdict, read_jsonl

AD_SOURCE = "meta_ad_library_apify"


@dataclass(frozen=True)
class ImportReport:
    rows: dict[str, int]
    issues: list[Issue]

    def summary(self) -> str:
        lines = [f"{table}: {count} rows" for table, count in self.rows.items()]
        counts = Counter((i.severity, i.check) for i in self.issues)
        lines += [f"{severity} {check}: {n}" for (severity, check), n in sorted(counts.items())]
        return "\n".join(lines)


def import_corpus(conn: psycopg.Connection, raw_dir: Path) -> ImportReport:
    ads, issues = parse_ads(read_jsonl(raw_dir / "corpus.jsonl"), "corpus.jsonl")
    known = {ad.ad_archive_id for ad in ads}
    labels, label_issues = _read_labels(raw_dir / "labels-v2.jsonl", known)
    verdicts, verdict_issues = _read_verdicts(raw_dir / "verdicts.jsonl", known)
    issues += label_issues + verdict_issues

    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO advertisers (page_id, page_name, page_likes, categories)
               VALUES (%s, %s, %s, %s)
               ON CONFLICT (page_id) DO UPDATE SET page_name = excluded.page_name,
                   page_likes = excluded.page_likes, categories = excluded.categories""",
            _advertisers(ads),
        )
        cur.executemany(
            """INSERT INTO ads VALUES
               (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (ad_id) DO UPDATE SET last_seen_date = excluded.last_seen_date,
                   is_active = excluded.is_active""",
            [_ad_row(ad) for ad in ads],
        )
        cur.executemany(
            """INSERT INTO teacher_labels VALUES (%s, %s, %s, %s, %s)
               ON CONFLICT (ad_id, model, schema_version) DO UPDATE SET
                   payload = excluded.payload, label_reason = excluded.label_reason""",
            labels,
        )
        cur.executemany(
            """INSERT INTO human_verdicts VALUES (%s, 'author', %s)
               ON CONFLICT (ad_id, rater) DO UPDATE SET verdict = excluded.verdict""",
            list(verdicts.items()),
        )
        cur.execute(
            "DELETE FROM import_issues WHERE source IN (%s, %s, %s)",
            ("corpus.jsonl", "labels-v2.jsonl", "verdicts.jsonl"),
        )
        cur.executemany(
            "INSERT INTO import_issues VALUES (%s, %s, %s, %s, %s)",
            [(i.source, i.record, i.check, i.severity, i.detail) for i in issues],
        )
    rows = {
        "advertisers": len({ad.page_id for ad in ads}),
        "ads": len(ads),
        "teacher_labels": len(labels),
        "human_verdicts": len(verdicts),
    }
    return ImportReport(rows, issues)


def _advertisers(ads: list[RawAd]) -> list[tuple[str, str, int, list[str]]]:
    """One row per page. Name and likes can differ between ads, the latest ad wins."""
    latest: dict[str, RawAd] = {}
    for ad in sorted(ads, key=lambda a: (a.start_date, a.ad_archive_id)):
        latest[ad.page_id] = ad
    return [
        (ad.page_id, ad.page_name, ad.page_like_count, ad.page_categories) for ad in latest.values()
    ]


def _ad_row(ad: RawAd) -> tuple[object, ...]:
    return (
        ad.ad_archive_id,
        ad.page_id,
        AD_SOURCE,
        ad.country,
        ad.segment,
        ad.display_format,
        ad.designed_static,
        ad.start_date,
        ad.end_date,
        ad.is_active,
        ad.ad_text,
        ad.ad_title,
        ad.cta_type,
        ad.link_url,
        ad.image_file,
        ad.image_w,
        ad.image_h,
    )


def _read_labels(
    path: Path, known: set[str]
) -> tuple[list[tuple[str, str, str, str, Jsonb]], list[Issue]]:
    labels, issues = [], []
    for number, row in read_jsonl(path):
        line = f"line {number}"
        if not isinstance(row, dict) or "error" in row:
            issues.append(Issue(path.name, line, "failed_label", "error"))
        elif row.get("ad_archive_id") not in known:
            issues.append(Issue(path.name, line, "unknown_ad", "error"))
        else:
            labels.append(
                (
                    row["ad_archive_id"],
                    row["model"],
                    row["schema_version"],
                    row["label_reason"],
                    # The local path is only valid on the machine that made the labels.
                    Jsonb({k: v for k, v in row.items() if k != "image_path"}),
                )
            )
    return labels, issues


def _read_verdicts(path: Path, known: set[str]) -> tuple[dict[str, str], list[Issue]]:
    verdicts: dict[str, str] = {}
    issues = []
    for number, row in read_jsonl(path):
        line = f"line {number}"
        try:
            verdict = RawVerdict.model_validate(row)
        except ValidationError:
            issues.append(Issue(path.name, line, "invalid_verdict", "error"))
            continue
        if verdict.ad_archive_id not in known:
            issues.append(Issue(path.name, line, "unknown_ad", "error"))
            continue
        earlier = verdicts.get(verdict.ad_archive_id)
        if earlier is not None and earlier != verdict.verdict:
            detail = f"{earlier} then {verdict.verdict}, last one kept"
            issues.append(Issue(path.name, line, "changed_verdict", "warning", detail))
        verdicts[verdict.ad_archive_id] = verdict.verdict
    return verdicts, issues
