"""Choose which ads the teacher labels.

A small model learns little from the tenth ad of the same brand or from the same picture twice.
So every picture is used once, the three sources get equal shares, and brands take turns.
"""

import json
import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import psycopg

from adeval.splits import same_pictures
from adeval.unionfind import UnionFind

SEED = 7
# Same shares as the brand split, so the labelled part of val and test is large enough to use.
SPLIT_SHARES = {"train": 0.7, "val": 0.15, "test": 0.15}


@dataclass(frozen=True)
class Candidate:
    ad_id: str
    brand_id: str
    split: str
    source: str
    image_file: str
    image_dhash: str


def candidates(conn: psycopg.Connection) -> list[Candidate]:
    """Designed ads with a readable image from the author's own pulls."""
    rows = conn.execute(
        """SELECT ad_id, brand_id, split, source, image_file, image_dhash
           FROM ads JOIN advertisers USING (page_id) JOIN brands USING (brand_id)
           WHERE designed_static AND contributor = 'author' AND image_dhash IS NOT NULL
           ORDER BY ad_id COLLATE "C" """
    )
    return [Candidate(*row) for row in rows]


def one_per_picture(ads: list[Candidate]) -> list[Candidate]:
    groups = UnionFind(ad.ad_id for ad in ads)
    first: dict[str, str] = {}
    for ad in ads:
        groups.union(first.setdefault(ad.image_dhash, ad.ad_id), ad.ad_id)
    hashes = list(first)
    for a, b in same_pictures(hashes):
        groups.union(first[hashes[a]], first[hashes[b]])
    by_id = {ad.ad_id: ad for ad in ads}
    return [by_id[min(group)] for group in groups.groups()]


def take_turns(ads: Iterable[Candidate], rng: random.Random) -> list[Candidate]:
    """Shuffled, with one ad of every brand before the second ad of any brand."""
    brands = defaultdict(list)
    for ad in sorted(ads, key=lambda ad: ad.ad_id):
        brands[ad.brand_id].append(ad)
    turns = []
    for brand in sorted(brands):
        own = brands[brand]
        rng.shuffle(own)
        turns += [(turn, rng.random(), ad) for turn, ad in enumerate(own)]
    return [ad for *_, ad in sorted(turns, key=lambda item: item[:2])]


def choose(ads: list[Candidate], size: int, split: str | None = None) -> list[Candidate]:
    """The first `size` ads in labelling order, or the first `size` of one split.

    The order does not depend on `size`: a larger sample starts with the whole smaller one, so
    labels that are already paid for are never wasted.
    """
    rng = random.Random(SEED)
    cells = defaultdict(list)
    for ad in one_per_picture(ads):
        cells[ad.source, ad.split].append(ad)
    queue = []
    for source, split in sorted(cells):
        ordered = take_turns(cells[source, split], rng)
        # The n-th ad of a cell is due when the whole sample has grown to n / share.
        queue += [
            ((n + 1) / SPLIT_SHARES[split], source, split, ad) for n, ad in enumerate(ordered)
        ]
    order = [ad for *_, ad in sorted(queue, key=lambda item: item[:3])]
    return [ad for ad in order if split in (None, ad.split)][:size]


def save(ads: list[Candidate], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(ad)) + "\n" for ad in ads), "utf-8")


def load(path: Path) -> list[Candidate]:
    return [Candidate(**json.loads(line)) for line in path.open(encoding="utf-8")]
