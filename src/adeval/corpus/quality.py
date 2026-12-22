"""Data quality checks on the raw corpus.

An error drops the row, because it would be wrong or ambiguous in the database.
A warning keeps the row and records a limitation that later steps have to handle.
"""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError

from adeval.corpus.records import RawAd

Severity = Literal["error", "warning"]

TEMPLATE_FIELD = re.compile(r"\{\{.*?\}\}")


@dataclass(frozen=True)
class Issue:
    source: str
    record: str
    check: str
    severity: Severity
    detail: str = ""


def parse_ads(rows: Iterable[tuple[int, Any]], source: str) -> tuple[list[RawAd], list[Issue]]:
    """Validate raw rows. Returns the usable ads and every issue found."""
    ads: dict[str, RawAd] = {}
    issues: list[Issue] = []
    for number, row in rows:
        line = f"line {number}"
        if isinstance(row, json.JSONDecodeError):
            issues.append(Issue(source, line, "invalid_json", "error", str(row)))
            continue
        try:
            ad = RawAd.model_validate(row)
        except ValidationError as error:
            fields = ", ".join(str(e["loc"][0]) if e["loc"] else "row" for e in error.errors())
            issues.append(Issue(source, line, "invalid_field", "error", fields))
            continue
        if ad.ad_archive_id in ads:
            issues.append(Issue(source, line, "duplicate_id", "error", ad.ad_archive_id))
            continue
        if ad.end_date < ad.start_date:
            issues.append(Issue(source, line, "ends_before_start", "error", ad.ad_archive_id))
            continue
        ads[ad.ad_archive_id] = ad
        issues.extend(_warnings(ad, source))
    return list(ads.values()), issues


def _warnings(ad: RawAd, source: str) -> list[Issue]:
    found: list[tuple[str, str]] = []
    if not ad.ad_text.strip():
        found.append(("empty_text", ""))
    if TEMPLATE_FIELD.search(ad.ad_text):
        found.append(("unfilled_template", ""))
    if not ad.link_url:
        found.append(("missing_link", ""))
    if not ad.cta_type:
        found.append(("missing_cta", ""))
    days = (ad.end_date - ad.start_date).days
    if days != ad.run_duration_days:
        found.append(("duration_mismatch", f"dates {days}, field {ad.run_duration_days}"))
    if min(ad.image_w, ad.image_h) < 200:
        found.append(("tiny_image", f"{ad.image_w}x{ad.image_h}"))
    return [Issue(source, ad.ad_archive_id, check, "warning", detail) for check, detail in found]
