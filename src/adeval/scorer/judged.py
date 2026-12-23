"""Pairs of real ads, judged blind by a person.

Half of the pairs show two ads of one brand, which is the choice the scorer will make for Gavri.
The other half shows two brands of the same category. Both ads come from the same source, so that
image quality does not give the brand away.

The order is made for stopping early: every block of 15 has the same mix of training, validation
and test brands. The last question of a block repeats an earlier pair with the sides swapped. How
often the person agrees with themselves is the most a scorer could reach.
"""

import base64
import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from io import BytesIO
from pathlib import Path

import numpy as np
import psycopg
from numpy.typing import NDArray

from adeval.embeddings import open_rgb
from adeval.scorer.pairs import Pair, is_animated
from adeval.splits import same_pictures

SEED = 20261223
QUESTIONS = 300
# The splits of the new pairs in one block. More than the natural 15% go to validation and test,
# because those sets are the smallest.
BLOCK = ("tr", "va", "tr", "te", "tr", "tr", "va", "tr", "te", "tr", "va", "tr", "te", "tr")
SPLITS = {"tr": "train", "va": "val", "te": "test"}
PAGE_IMAGE_SIZE = 560
# Near copies, such as one ad with another quote. Real design variants reach 0.948, so a few copies
# in another size (0.947) stay in.
MAX_SIMILARITY = 0.95
# Meta's grey "no image" picture, saved for this ad instead of the real one.
PLACEHOLDER_AD = "1676879000795562"

Vectors = Mapping[str, NDArray[np.float64]]


@dataclass(frozen=True)
class RealAd:
    ad_id: str
    sha256: str
    dhash: str | None
    brand_id: str
    split: str
    source: str
    category: str
    image_file: str


@dataclass(frozen=True)
class Question:
    left: str
    right: str
    kind: str
    split: str
    # Position of the earlier question with the same two ads, or None for a new pair.
    repeats: int | None = None


def load_real_ads(conn: psycopg.Connection) -> list[RealAd]:
    """One ad per picture. Without the co-founder's ads and those that already have a verdict."""
    rows = conn.execute(
        """SELECT DISTINCT ON (image_sha256) ad_id, image_sha256, image_dhash, brand_id, split,
                  CASE WHEN source LIKE 'foreplay%%' THEN 'foreplay' ELSE 'meta' END,
                  lower(coalesce(categories[1], '')), image_file
           FROM ads JOIN advertisers USING (page_id) JOIN brands USING (brand_id)
           WHERE designed_static AND image_sha256 IS NOT NULL
             AND curation IS DISTINCT FROM 'duplicate'
             AND image_sha256 NOT IN (
                 SELECT image_sha256 FROM ads LEFT JOIN human_verdicts USING (ad_id)
                 WHERE image_sha256 IS NOT NULL
                   AND (verdict IS NOT NULL OR contributor = 'cofounder'))
           ORDER BY image_sha256, ad_id COLLATE "C" """
    )
    return [RealAd(*row) for row in rows]


def load_vectors(conn: psycopg.Connection, ads: Iterable[RealAd]) -> Vectors:
    """Embedding of every ad, by picture. Every ad must have exactly one."""
    pictures = {ad.ad_id: ad.sha256 for ad in ads}
    rows = conn.execute(
        "SELECT ad_id, embedding::text FROM image_embeddings WHERE ad_id = ANY(%s)",
        (list(pictures),),
    ).fetchall()
    if len(rows) != len(pictures):
        raise ValueError(f"{len(rows)} embeddings for {len(pictures)} ads")
    return {pictures[ad_id]: np.array(json.loads(text), np.float64) for ad_id, text in rows}


def without_placeholders(ads: Sequence[RealAd], vectors: Vectors) -> list[RealAd]:
    """Leave out every copy of the "no image" picture, whatever its size."""
    known = next((vectors[ad.sha256] for ad in ads if ad.ad_id == PLACEHOLDER_AD), None)
    if known is None:
        return list(ads)
    return [ad for ad in ads if vectors[ad.sha256] @ known < MAX_SIMILARITY]


def _too_similar(a: RealAd, b: RealAd, vectors: Vectors) -> bool:
    if a.dhash and b.dhash and same_pictures([a.dhash, b.dhash]):
        return True
    return bool(vectors[a.sha256] @ vectors[b.sha256] >= MAX_SIMILARITY)


class _Pool:
    """Hands out unused ads, brands that were used least first."""

    def __init__(
        self, ads: Iterable[RealAd], vectors: Vectors, image_dir: Path, rng: random.Random
    ) -> None:
        self._vectors = vectors
        self._image_dir = image_dir
        self._rng = rng
        self._uses: dict[str, int] = defaultdict(int)
        self._brands: dict[tuple[str, str], dict[str, list[RealAd]]] = defaultdict(dict)
        for ad in sorted(ads, key=lambda ad: ad.sha256):
            self._brands[ad.split, ad.source].setdefault(ad.brand_id, []).append(ad)
        for brands in self._brands.values():
            for owned in brands.values():
                rng.shuffle(owned)

    def _partner(self, first: RealAd, kind: str) -> RealAd | None:
        brands = self._brands[first.split, first.source]
        if kind == "same_brand":
            choices = [
                ad for ad in brands[first.brand_id] if not _too_similar(ad, first, self._vectors)
            ]
        else:
            choices = [
                ad
                for brand, owned in brands.items()
                if brand != first.brand_id
                for ad in owned
                if ad.category and ad.category == first.category
            ]
        self._rng.shuffle(choices)
        choices.sort(key=lambda ad: self._uses[ad.brand_id])
        return next((ad for ad in choices if ad is not first and self._usable(ad)), None)

    def _usable(self, ad: RealAd) -> bool:
        return not is_animated(self._image_dir / ad.image_file)

    def draw(self, split: str, source: str, kind: str) -> tuple[RealAd, RealAd] | None:
        brands = self._brands[split, source]
        names = self._rng.sample(sorted(brands), len(brands))
        for name in sorted(names, key=lambda name: self._uses[name]):
            for first in brands[name]:
                if not self._usable(first):
                    continue
                second = self._partner(first, kind)
                if second is None:
                    break
                for ad in (first, second):
                    brands[ad.brand_id].remove(ad)
                    self._uses[ad.brand_id] += 1
                return first, second
        return None


def draw_questions(
    ads: Iterable[RealAd], vectors: Vectors, image_dir: Path, count: int = QUESTIONS
) -> list[Question]:
    rng = random.Random(SEED)
    pool = _Pool(ads, vectors, image_dir, rng)
    questions: list[Question] = []
    drawn = dict.fromkeys(("train", "val", "test"), 0)
    while len(questions) < count:
        block = len(questions)
        for split in (SPLITS[short] for short in BLOCK):
            # Counted per split, so that every split gets the same mix of sources and kinds.
            number = drawn[split]
            drawn[split] += 1
            # The wanted mix first. A small split can run out of one combination.
            for turn in range(4):
                source = ("meta", "foreplay")[(number + turn // 2) % 2]
                kind = ("same_brand", "same_category")[(number // 2 + turn) % 2]
                if found := pool.draw(split, source, kind):
                    break
            else:
                raise ValueError(f"no pair left for {split} brands")
            left, right = rng.sample(found, 2)
            questions.append(Question(left.ad_id, right.ad_id, kind, split))
        # Taken from the block before, so the person has seen at least 14 other pairs since then.
        at = rng.randrange(max(0, block - len(BLOCK) - 1), max(1, block - 1))
        earlier = questions[at]
        questions.append(replace(earlier, left=earlier.right, right=earlier.left, repeats=at))
    return questions[:count]


def save_questions(questions: Sequence[Question], path: Path) -> None:
    path.write_text(json.dumps([asdict(q) for q in questions], indent=1), "utf-8")


def load_questions(path: Path) -> list[Question]:
    return [Question(**row) for row in json.loads(path.read_text("utf-8"))]


def fingerprint(questions: Sequence[Question]) -> str:
    rows = json.dumps([asdict(q) for q in questions])
    return hashlib.sha256(rows.encode()).hexdigest()[:16]


def build_page(questions: Sequence[Question], ads: Iterable[RealAd], image_dir: Path) -> str:
    """One HTML file with the images inside. It does not show brand, split or repeats."""
    files = {ad.ad_id: image_dir / ad.image_file for ad in ads}

    def data_url(ad_id: str) -> str:
        image = open_rgb(files[ad_id])
        image.thumbnail((PAGE_IMAGE_SIZE, PAGE_IMAGE_SIZE))
        content = BytesIO()
        image.save(content, "JPEG", quality=82)
        return "data:image/jpeg;base64," + base64.b64encode(content.getvalue()).decode()

    images = {ad_id: data_url(ad_id) for q in questions for ad_id in (q.left, q.right)}
    names = {ad_id: number for number, ad_id in enumerate(images)}
    payload = {
        "sample": fingerprint(questions),
        "images": list(images.values()),
        "pairs": [[names[q.left], names[q.right]] for q in questions],
    }
    template = Path(__file__).with_name("judged_page.html").read_text("utf-8")
    return template.replace("__DATA__", json.dumps(payload))


def load_answers(path: Path, questions: Sequence[Question]) -> list[str | None]:
    """ "left", "right", "same" or None per question. Refuses answers to another sample."""
    data = json.loads(path.read_text("utf-8"))
    if data["sample"] != fingerprint(questions) or len(data["answers"]) != len(questions):
        raise ValueError("these answers belong to another sample")
    answers: list[str | None] = data["answers"]
    return answers


def chosen_ad(question: Question, answer: str | None) -> str | None:
    return {"left": question.left, "right": question.right}.get(answer or "")


def self_agreement(questions: Sequence[Question], answers: Sequence[str | None]) -> tuple[int, int]:
    """(same choice both times, repeated pairs where the person chose an ad both times)."""
    agreed = total = 0
    for question, answer in zip(questions, answers, strict=True):
        if question.repeats is None:
            continue
        first = chosen_ad(questions[question.repeats], answers[question.repeats])
        second = chosen_ad(question, answer)
        if first and second:
            total += 1
            agreed += first == second
    return agreed, total


def judged_pairs(
    conn: psycopg.Connection, questions: Sequence[Question], answers: Sequence[str | None]
) -> list[Pair]:
    """Pairs with a clear answer. Repeats only measure the person and are not used again."""
    owners: dict[str, tuple[str, str, str, str]] = {
        ad_id: (sha256, brand, split, contributor)
        for ad_id, sha256, brand, split, contributor in conn.execute(
            """SELECT ad_id, image_sha256, brand_id, split, contributor
               FROM ads JOIN advertisers USING (page_id) JOIN brands USING (brand_id)
               WHERE ad_id = ANY(%s)""",
            (sorted({ad_id for q in questions for ad_id in (q.left, q.right)}),),
        )
    }
    pairs = []
    for question, answer in zip(questions, answers, strict=True):
        better = chosen_ad(question, answer)
        if better is None or question.repeats is not None:
            continue
        worse = question.right if better == question.left else question.left
        good, bad = owners[better], owners[worse]
        if good[2] != bad[2]:
            continue  # More data moved one of the brands to another split.
        contributor = max(good[3], bad[3])
        pairs.append(Pair("judged", question.kind, good[0], bad[0], good[1], good[2], contributor))
    return pairs
