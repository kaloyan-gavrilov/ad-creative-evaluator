"""Blind check of the generated pairs by a person.

The training labels assume that the degraded version is worse and that the placebo is as good
as the original. This page measures both assumptions. The sides are shuffled and the page does
not say which question is shown.
"""

import base64
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from adeval.degrade.pairs import SEED, Triple, read_manifest

DEGRADED_PER_KIND = 10
PLACEBO_PER_KIND = 4


@dataclass(frozen=True)
class Question:
    """`left` and `right` are image files. Exactly one of them is the placebo."""

    kind: str
    compared_with: str
    left: str
    right: str
    placebo_left: bool


def draw_questions(triples: list[Triple]) -> list[Question]:
    """The same number of questions per kind, at most one per brand and kind."""
    rng = random.Random(SEED)
    by_kind: dict[str, dict[str, Triple]] = defaultdict(dict)
    for triple in rng.sample(triples, len(triples)):
        by_kind[triple.kind].setdefault(triple.brand_id, triple)
    questions = []
    for kind, brands in sorted(by_kind.items()):
        chosen = list(brands.values())[: DEGRADED_PER_KIND + PLACEBO_PER_KIND]
        for number, triple in enumerate(chosen):
            compared = "degraded" if number < DEGRADED_PER_KIND else "original"
            other = triple.degraded if compared == "degraded" else triple.original
            placebo_left = rng.random() < 0.5
            left, right = (triple.placebo, other) if placebo_left else (other, triple.placebo)
            questions.append(Question(kind, compared, left, right, placebo_left))
    rng.shuffle(questions)
    return questions


def build_judge_page(folder: Path) -> str:
    """One self-contained HTML file. File names are left out, because they give the answer away."""

    def data_url(name: str) -> str:
        content = base64.b64encode((folder / name).read_bytes()).decode()
        return f"data:image/jpeg;base64,{content}"

    questions = draw_questions(list(read_manifest(folder)))
    payload = json.dumps([[data_url(q.left), data_url(q.right)] for q in questions])
    template = Path(__file__).with_name("judge_page.html").read_text("utf-8")
    return template.replace("__DATA__", payload)


def score_answers(folder: Path, answers: list[str | None]) -> dict[str, dict[str, float]]:
    """Counts per kind. `answers` holds "left", "right", "same" or None in page order."""
    questions = draw_questions(list(read_manifest(folder)))
    if len(answers) != len(questions):
        raise ValueError(f"{len(answers)} answers for {len(questions)} questions")
    result: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for question, answer in zip(questions, answers, strict=True):
        if answer is None:
            continue
        if answer == "same":
            outcome = "same"
        else:
            better_placebo = (answer == "left") == question.placebo_left
            outcome = "placebo_better" if better_placebo else f"{question.compared_with}_better"
        for kind in (question.kind, "all"):
            result[f"{kind} vs {question.compared_with}"][outcome] += 1
    return {name: dict(counts) for name, counts in sorted(result.items())}
