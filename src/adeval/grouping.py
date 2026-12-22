"""Group ads of one page into campaigns.

Meta does not publish which campaign an ad belongs to. The working definition is: ads of the
same page that promote the same offer and were launched in the same push.

Two methods are stored side by side:
    baseline  same page and same start date
    v1        started at most MAX_GAP_DAYS apart AND evidence that the offer is the same
"""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from itertools import combinations

import psycopg
from rapidfuzz import fuzz

from adeval.links import landing_page

# Fixed before any pair was hand-labelled, so the labelled sample is a fair test of them.
MAX_GAP_DAYS = 14
SAME_TEXT = 0.85
MIN_TEXT_LENGTH = 20


@dataclass(frozen=True)
class AdFacts:
    ad_id: str
    start: date
    text: str = ""
    landing: str | None = None
    image_sha256: str | None = None


def normalise_text(text: str) -> str:
    """Keep letters and digits only: emoji and punctuation change between variants."""
    kept = "".join(c if c.isalnum() else " " for c in text.casefold())
    return " ".join(kept.split())


def text_similarity(a: AdFacts, b: AdFacts) -> float | None:
    """0 to 1, or None when a text is too short to say anything."""
    x, y = normalise_text(a.text), normalise_text(b.text)
    if min(len(x), len(y)) < MIN_TEXT_LENGTH:
        return None
    return fuzz.ratio(x, y) / 100


def same_offer(a: AdFacts, b: AdFacts) -> bool:
    if a.landing and b.landing:
        # Shops reuse one text template for many products, so two different product pages
        # outweigh a similar text.
        return a.landing == b.landing
    if a.image_sha256 and a.image_sha256 == b.image_sha256:
        return True
    similarity = text_similarity(a, b)
    return similarity is not None and similarity >= SAME_TEXT


def group_baseline(ads: list[AdFacts]) -> list[list[str]]:
    by_date = defaultdict(list)
    for ad in ads:
        by_date[ad.start].append(ad.ad_id)
    return sorted(sorted(group) for group in by_date.values())


def group_v1(ads: list[AdFacts]) -> list[list[str]]:
    """Join pairs with the same offer, closest start dates first.

    A merge that would make a campaign start over more than MAX_GAP_DAYS is refused.
    Without that limit an always-on ad relaunched every week would chain into one campaign.
    """
    ads = sorted(ads, key=lambda ad: (ad.start, ad.ad_id))
    group_of = {ad.ad_id: [ad] for ad in ads}
    pairs = sorted(combinations(ads, 2), key=lambda p: (p[1].start - p[0].start).days)
    for a, b in pairs:
        if (b.start - a.start).days > MAX_GAP_DAYS:
            break
        first, second = group_of[a.ad_id], group_of[b.ad_id]
        if first is second or not same_offer(a, b):
            continue
        merged = first + second
        starts = [ad.start for ad in merged]
        if (max(starts) - min(starts)).days <= MAX_GAP_DAYS:
            for ad in merged:
                group_of[ad.ad_id] = merged
    unique = {id(group): group for group in group_of.values()}
    return sorted(sorted(ad.ad_id for ad in group) for group in unique.values())


METHODS: dict[str, Callable[[list[AdFacts]], list[list[str]]]] = {
    "baseline": group_baseline,
    "v1": group_v1,
}


def load_pages(conn: psycopg.Connection) -> dict[str, list[AdFacts]]:
    """Designed statics by page. Catalog automation has no campaign creatives to compare."""
    pages = defaultdict(list)
    for page_id, ad_id, start, text, link, sha256 in conn.execute(
        """SELECT page_id, ad_id, start_date, ad_text, link_url, image_sha256
           FROM ads WHERE designed_static ORDER BY page_id, ad_id"""
    ):
        pages[page_id].append(AdFacts(ad_id, start, text, landing_page(link), sha256))
    return dict(pages)


def assign_campaigns(conn: psycopg.Connection) -> None:
    pages = load_pages(conn)
    with conn.transaction(), conn.cursor() as cur:
        for method, group in METHODS.items():
            cur.execute("DELETE FROM campaign_members WHERE method = %s", (method,))
            cur.executemany(
                "INSERT INTO campaign_members VALUES (%s, %s, %s)",
                [
                    # The first ad id names the campaign, so ids are stable between runs.
                    (method, ad_id, members[0])
                    for ads in pages.values()
                    for members in group(ads)
                    for ad_id in members
                ],
            )
