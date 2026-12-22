"""Hand-labelled ad pairs that measure how good the campaign grouping is.

Random pairs would almost never be from one campaign, so pairs are drawn from four strata:
what the baseline says times what v1 says. Every stratum counts by the number of pages it
represents, so the scores estimate "a typical advertiser", and one shop with 99 ads cannot
dominate them. Pairs with byte-identical images are left out: they are trivial to group and
useless for comparing creatives.
"""

import base64
import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from io import BytesIO
from itertools import combinations
from pathlib import Path

import psycopg
from PIL import Image

SEED = 20261222
PER_STRATUM = 30
MAX_GAP_DAYS = 30


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    stratum: str
    weight: float


@dataclass(frozen=True)
class Score:
    precision: float
    recall: float


def draw_sample(conn: psycopg.Connection) -> list[Pair]:
    strata: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    pages = defaultdict(list)
    for page_id, *ad in conn.execute(
        """SELECT page_id, ad_id, start_date, image_sha256, b.campaign_id, v.campaign_id
           FROM ads JOIN campaign_members b USING (ad_id) JOIN campaign_members v USING (ad_id)
           WHERE b.method = 'baseline' AND v.method = 'v1'
                 AND source = 'meta_ad_library_apify' ORDER BY page_id, ad_id"""
    ):
        pages[page_id].append(ad)
    for page_id, ads in pages.items():
        for (a, start_a, image_a, *groups_a), (b, start_b, image_b, *groups_b) in combinations(
            ads, 2
        ):
            if abs((start_a - start_b).days) > MAX_GAP_DAYS:
                continue
            if image_a is not None and image_a == image_b:
                continue
            baseline, v1 = (x == y for x, y in zip(groups_a, groups_b, strict=True))
            strata[f"baseline={baseline:d} v1={v1:d}"][page_id].append((a, b))

    rng = random.Random(SEED)
    sample = []
    for stratum, by_page in sorted(strata.items()):
        chosen = rng.sample(sorted(by_page), min(PER_STRATUM, len(by_page)))
        weight = len(by_page) / len(chosen)
        sample += [Pair(*rng.choice(by_page[page]), stratum, weight) for page in chosen]
    rng.shuffle(sample)
    return sample


def save_sample(sample: list[Pair], path: Path) -> None:
    path.write_text(json.dumps([asdict(pair) for pair in sample], indent=1), "utf-8")


def load_sample(path: Path) -> list[Pair]:
    return [Pair(**row) for row in json.loads(path.read_text("utf-8"))]


def load_answers(path: Path) -> dict[tuple[str, str], bool]:
    """Answers exported by the labelling page. "unsure" pairs are left out."""
    rows = json.loads(path.read_text("utf-8"))
    return {(r["a"], r["b"]): r["answer"] == "same" for r in rows if r["answer"] != "unsure"}


def score(
    sample: list[Pair], answers: dict[tuple[str, str], bool], predicted: dict[str, str]
) -> Score:
    """Weighted precision and recall of one method. `predicted` maps ad id to campaign id."""
    hit = found = actual = 0.0
    for pair in sample:
        same = answers.get((pair.a, pair.b))
        if same is None:
            continue
        guess = predicted[pair.a] == predicted[pair.b]
        found += pair.weight * guess
        actual += pair.weight * same
        hit += pair.weight * (guess and same)
    nan = float("nan")
    return Score(hit / found if found else nan, hit / actual if actual else nan)


def interval(
    sample: list[Pair],
    answers: dict[tuple[str, str], bool],
    predicted: dict[str, str],
    rounds: int = 2000,
) -> tuple[Score, Score]:
    """95% bootstrap interval, resampling inside each stratum."""
    rng = random.Random(SEED)
    strata = defaultdict(list)
    for pair in sample:
        strata[pair.stratum].append(pair)
    scores = [
        score(
            [p for pairs in strata.values() for p in rng.choices(pairs, k=len(pairs))],
            answers,
            predicted,
        )
        for _ in range(rounds)
    ]

    def bounds(values: list[float]) -> tuple[float, float]:
        kept = sorted(v for v in values if v == v)
        if not kept:
            return float("nan"), float("nan")
        return kept[int(0.025 * len(kept))], kept[int(0.975 * len(kept))]

    precision = bounds([s.precision for s in scores])
    recall = bounds([s.recall for s in scores])
    return Score(precision[0], recall[0]), Score(precision[1], recall[1])


def build_label_page(conn: psycopg.Connection, sample: list[Pair], image_dir: Path) -> str:
    """One self-contained HTML file. It does not show what the methods predicted."""
    ids = {ad_id for pair in sample for ad_id in (pair.a, pair.b)}
    ads = {
        ad_id: {
            "page": page,
            "start": start.isoformat(),
            "text": text,
            "link": link or "",
            "image": _thumbnail(image_dir / file),
        }
        for ad_id, page, start, text, link, file in conn.execute(
            """SELECT ad_id, page_name, start_date, ad_text, link_url, image_file
               FROM ads JOIN advertisers USING (page_id) WHERE ad_id = ANY(%s)""",
            (list(ids),),
        )
    }
    data = {"pairs": [[pair.a, pair.b] for pair in sample], "ads": ads}
    # Ad text is written by strangers. "<" is escaped so it cannot close the script element.
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("label_page.html").read_text("utf-8")
    return template.replace("__DATA__", payload)


def _thumbnail(path: Path) -> str:
    with Image.open(path) as image:
        small = image.convert("RGB")
        small.thumbnail((420, 420))
    buffer = BytesIO()
    small.save(buffer, "JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
