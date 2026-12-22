"""Merge pages into brands and give every brand a fixed train/val/test split.

The split of a brand comes from a hash of its id, not from a random shuffle. New brands
added later (for example from Foreplay) therefore never move an existing brand.
"""

import hashlib
from collections import defaultdict
from dataclasses import dataclass

import psycopg

from adeval.links import site
from adeval.unionfind import UnionFind

SEED = "adeval-split-v1"
VAL_SHARE = 0.15
TEST_SHARE = 0.15


@dataclass(frozen=True)
class PageEvidence:
    """What we know about a page that can link it to another page of the same brand."""

    page_id: str
    name: str
    sites: frozenset[str] = frozenset()
    image_hashes: frozenset[str] = frozenset()


def merge_pages(pages: list[PageEvidence]) -> list[list[str]]:
    """Pages with the same name, website or an identical image belong to one brand.

    Merging too much only makes the split a bit less even. Merging too little leaks a
    brand into the test set, so any single piece of evidence is enough.
    """
    by_evidence = defaultdict(list)
    for page in pages:
        by_evidence["name", " ".join(page.name.casefold().split())].append(page.page_id)
        for value in page.sites:
            by_evidence["site", value].append(page.page_id)
        for value in page.image_hashes:
            by_evidence["image", value].append(page.page_id)
    brands = UnionFind(page.page_id for page in pages)
    for first, *others in by_evidence.values():
        for other in others:
            brands.union(first, other)
    return brands.groups()


def hash_split(brand_id: str) -> str:
    digest = hashlib.sha256(f"{SEED}:{brand_id}".encode()).digest()
    position = int.from_bytes(digest[:8]) / 2**64
    if position < TEST_SHARE:
        return "test"
    return "val" if position < TEST_SHARE + VAL_SHARE else "train"


def choose_split(brand_id: str, earlier: set[str]) -> str:
    """Keep the earlier split of the brand's pages.

    If new evidence joins brands from different splits, the merged brand goes to the one
    closest to training. The test set may shrink but never contains a brand seen in training.
    """
    for split in ("train", "val", "test"):
        if split in earlier:
            return split
    return hash_split(brand_id)


def assign_splits(conn: psycopg.Connection) -> None:
    images: dict[str, set[str]] = defaultdict(set)
    sites: dict[str, set[str]] = defaultdict(set)
    for page_id, link, sha256 in conn.execute("SELECT page_id, link_url, image_sha256 FROM ads"):
        if (domain := site(link)) is not None:
            sites[page_id].add(domain)
        if sha256 is not None:
            images[page_id].add(sha256)
    names = conn.execute("SELECT page_id, page_name FROM advertisers ORDER BY page_id").fetchall()
    earlier: dict[str, str] = dict(
        conn.execute("SELECT page_id, split FROM advertisers JOIN brands USING (brand_id)")
    )
    brands = merge_pages(
        [PageEvidence(p, name, frozenset(sites[p]), frozenset(images[p])) for p, name in names]
    )
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("UPDATE advertisers SET brand_id = NULL")
        cur.execute("DELETE FROM brands")
        for pages in brands:
            brand_id = min(pages, key=int)
            split = choose_split(brand_id, {earlier[p] for p in pages if p in earlier})
            cur.execute("INSERT INTO brands VALUES (%s, %s)", (brand_id, split))
            cur.execute(
                "UPDATE advertisers SET brand_id = %s WHERE page_id = ANY(%s)", (brand_id, pages)
            )


def split_fingerprint(conn: psycopg.Connection) -> str:
    """Hash of the whole assignment. Logged with every experiment to prove the split is fixed."""
    rows = conn.execute(
        """SELECT page_id, split FROM advertisers JOIN brands USING (brand_id)
           ORDER BY page_id COLLATE "C" """
    )
    return hashlib.sha256("\n".join(f"{p},{s}" for p, s in rows).encode()).hexdigest()[:16]
