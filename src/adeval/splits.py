"""Merge pages into brands and give every brand a fixed train/val/test split.

The split of a brand comes from a hash of its id, not from a random shuffle. New brands
added later (for example from Foreplay) therefore never move an existing brand.
"""

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psycopg

from adeval.links import site
from adeval.unionfind import UnionFind

SEED = "adeval-split-v1"
VAL_SHARE = 0.15
TEST_SHARE = 0.15

# Checked on 24,608 designed statics: every pair of different brands up to 9 bits apart shows the
# same picture, and the first false match is at 12 bits.
MAX_HASH_DISTANCE = 10
# Nearly flat pictures have almost no set bits, so they look alike without being the same.
MIN_HASH_BITS = 40


@dataclass(frozen=True)
class PageEvidence:
    """What we know about a page that can link it to another page of the same brand."""

    page_id: str
    name: str
    sites: frozenset[str] = frozenset()
    image_hashes: frozenset[str] = frozenset()
    brand: str | None = None


def merge_pages(pages: list[PageEvidence]) -> list[list[str]]:
    """Pages with the same name, website or image belong to one brand. `brand` is a second name,
    given by hand to pages such as "Lidl Bulgaria" that nothing else links to the other pages.

    Merging too much only makes the split a bit less even. Merging too little leaks a
    brand into the test set, so any single piece of evidence is enough.
    """
    by_evidence = defaultdict(list)
    for page in pages:
        for name in {_normal(page.name), _normal(page.brand or page.name)}:
            by_evidence["name", name].append(page.page_id)
        for value in page.sites:
            by_evidence["site", value].append(page.page_id)
        for value in page.image_hashes:
            by_evidence["image", value].append(page.page_id)
    brands = UnionFind(page.page_id for page in pages)
    for first, *others in by_evidence.values():
        for other in others:
            brands.union(first, other)
    return brands.groups()


def _normal(name: str) -> str:
    return " ".join(name.casefold().split())


def same_pictures(hashes: list[str]) -> list[tuple[int, int]]:
    """Index pairs of difference hashes that belong to the same picture."""
    if not hashes:
        return []
    words = np.array([list(bytes.fromhex(h)) for h in hashes], np.uint8).view(np.uint64)
    detailed = np.bitwise_count(words).sum(axis=1) >= MIN_HASH_BITS
    pairs = []
    for i in np.flatnonzero(detailed):
        distance = np.bitwise_count(words[i + 1 :] ^ words[i]).sum(axis=1)
        close = np.flatnonzero((distance <= MAX_HASH_DISTANCE) & detailed[i + 1 :])
        pairs += [(int(i), int(i + 1 + j)) for j in close]
    return pairs


def load_brand_pages(path: Path) -> dict[str, str]:
    """Page id to brand name, from a file that lists the pages of each brand."""
    brands: dict[str, dict[str, str]] = json.loads(path.read_text("utf-8"))
    return {page_id: brand for brand, pages in brands.items() for page_id in pages}


def _page_order(page_id: str) -> tuple[bool, int, str]:
    """Meta page ids by number, then the few brands known only by their Foreplay id."""
    return (False, int(page_id), "") if page_id.isdigit() else (True, 0, page_id)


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


def assign_splits(conn: psycopg.Connection, brand_pages: dict[str, str] | None = None) -> None:
    brand_pages = brand_pages or {}
    images: dict[str, set[str]] = defaultdict(set)
    sites: dict[str, set[str]] = defaultdict(set)
    pictures: dict[tuple[str, str], None] = {}
    for page_id, link, sha256, dhash in conn.execute(
        "SELECT page_id, link_url, image_sha256, image_dhash FROM ads ORDER BY ad_id"
    ):
        if (domain := site(link)) is not None:
            sites[page_id].add(domain)
        if sha256 is not None:
            images[page_id].add(sha256)
        if dhash is not None:
            pictures[page_id, dhash] = None
    owners = list(pictures)
    for a, b in same_pictures([dhash for _, dhash in owners]):
        key = f"{owners[a][1]}~{owners[b][1]}"
        images[owners[a][0]].add(key)
        images[owners[b][0]].add(key)
    names = conn.execute("SELECT page_id, page_name FROM advertisers ORDER BY page_id").fetchall()
    earlier: dict[str, str] = dict(
        conn.execute("SELECT page_id, split FROM advertisers JOIN brands USING (brand_id)")
    )
    brands = merge_pages(
        [
            PageEvidence(p, name, frozenset(sites[p]), frozenset(images[p]), brand_pages.get(p))
            for p, name in names
        ]
    )
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("UPDATE advertisers SET brand_id = NULL")
        cur.execute("DELETE FROM brands")
        for pages in brands:
            brand_id = min(pages, key=_page_order)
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
