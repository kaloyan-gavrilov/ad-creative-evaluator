"""Is the teacher right? Three checks: hand labels, the older labels, and damaged ads.

Agreement between two models only shows that a question is clear. The hand labels and the damaged
ads are the checks that count, because there the right answer does not come from a model.
"""

import json
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adeval.teacher.labels import Label, json_schema
from adeval.teacher.run import read_rows
from adeval.teacher.sample import Candidate

SEED = 7
MIN_ADS = 20
Labels = dict[str, dict[str, Any]]

# Damage of the generated pairs, the question that should notice it, and answers from good to bad.
DAMAGE: dict[str, tuple[str, list[Any]]] = {
    "contrast_drop": ("readability", ["thumbnail", "full_size", "partly_unreadable"]),
    "bad_crop": ("text_collision", [False, True]),
    "clutter": ("groups", ["1-3", "4-6", "7+"]),
}


@dataclass(frozen=True)
class Agreement:
    question: str
    ads: int
    share: float
    kappa: float
    low: float
    high: float


def read_labels(path: Path) -> Labels:
    """Labels of a teacher run, or answers from the hand-labelling page."""
    return {row["ad_id"]: row["label"] for row in read_rows(path) if row["label"]}


def read_old_labels(path: Path) -> Labels:
    """The 549 labels of August 2026, as far as their questions match the new ones."""
    return {row["ad_archive_id"]: _translate(row) for row in read_rows(path)}


def _translate(old: dict[str, Any]) -> dict[str, Any]:
    copy, brand = old["copy"], old["brand_elements"]
    if not brand["logo_present"]:
        # A brand name set as type counts as a logo now, but its position was not asked.
        logo = None if brand["brandmark_present"] else "none"
    elif brand["logo_on_product"]:
        logo = "product_only"
    else:
        place = brand["logo_position"].split("_")[0]
        logo = {"center": "middle", "on": "product_only"}.get(place, place)
    label = {
        "message": {"on_image": "full", "split": "hook", "body_copy": "none"}[
            old["message_placement"]
        ],
        "logo_position": logo,
        "product_visible": brand["product_shown"],
        "button": copy["ctaLabel"] is not None,
        "proof": copy["proof"] is not None,
        "contact": copy["contactBlock"] is not None,
    }
    return {question: answer for question, answer in label.items() if answer is not None}


def kappa(pairs: Sequence[tuple[Any, Any]]) -> float:
    """Cohen's kappa: 0 is what guessing gives, 1 is full agreement."""
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(left[answer] * right[answer] for answer in left) / len(pairs) ** 2
    if chance == 1:
        return float("nan")  # Both gave one and the same answer every time.
    return (sum(a == b for a, b in pairs) / len(pairs) - chance) / (1 - chance)


def compare(first: Labels, second: Labels, rounds: int = 1000) -> list[Agreement]:
    """Agreement per question on the ads that both have, with a 95% bootstrap interval."""
    rng = random.Random(SEED)
    result = []
    for question in Label.model_fields:
        pairs = [
            (first[ad][question], second[ad][question])
            for ad in sorted(first.keys() & second.keys())
            if question in first[ad] and question in second[ad]
        ]
        if len(pairs) < MIN_ADS:
            continue
        draws = sorted(
            k for _ in range(rounds) if (k := kappa(rng.choices(pairs, k=len(pairs)))) == k
        )
        low, high = (
            (draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws))])
            if draws
            else (float("nan"), float("nan"))
        )
        share = sum(a == b for a, b in pairs) / len(pairs)
        result.append(Agreement(question, len(pairs), share, kappa(pairs), low, high))
    return result


def damaged_ads(manifest: Path, per_kind: int = 20) -> list[Candidate]:
    """Placebo and damaged versions from the manifest of the generated pairs, one ad per brand."""
    rng = random.Random(SEED)
    rows = read_rows(manifest)
    rng.shuffle(rows)
    ads = []
    for kind in DAMAGE:
        brands = {row["brand_id"]: row for row in rows if row["kind"] == kind}
        for row in list(brands.values())[:per_kind]:
            ads += [
                Candidate(
                    ad_id=f"{kind}/{row['ad_id']}/{version}",
                    brand_id=row["brand_id"],
                    split=row["split"],
                    source="generated",
                    image_file=row[version],
                    image_dhash="",
                )
                for version in ("placebo", "degraded")
            ]
    return ads


def notices_damage(labels: Labels) -> dict[str, dict[str, int]]:
    """Per kind of damage: how often the damaged version gets a worse, equal or better answer."""
    result = {kind: {"worse": 0, "same": 0, "better": 0} for kind in DAMAGE}
    for ad_id, label in labels.items():
        kind, _, version = ad_id.split("/")
        placebo = labels.get(ad_id.replace("/degraded", "/placebo"))
        if version != "degraded" or placebo is None:
            continue
        question, scale = DAMAGE[kind]
        if label[question] not in scale or placebo[question] not in scale:
            continue  # "no_text" has no place on the scale.
        step = scale.index(label[question]) - scale.index(placebo[question])
        result[kind]["worse" if step > 0 else "better" if step < 0 else "same"] += 1
    return result


def build_hand_page(images: dict[str, str]) -> str:
    """One self-contained HTML file with the teacher's questions. `images` maps ad id to base64.

    The niche is left out: it is obvious and would only make the work longer.
    """
    questions = {k: v for k, v in json_schema()["properties"].items() if k != "niche"}
    data = {"ads": [{"id": ad, "image": image} for ad, image in images.items()]}
    payload = json.dumps(data | {"questions": questions})
    template = Path(__file__).with_name("hand_page.html").read_text("utf-8")
    return template.replace("__DATA__", payload.replace("<", "\\u003c"))
