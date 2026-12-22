"""Train the scorer and the noise floor on the same pairs and measure both on unseen brands."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from adeval.embeddings import Embeddings
from adeval.scorer.evaluate import Accuracy, accuracy, control_gap, evaluate, lead
from adeval.scorer.model import LinearScorer, train
from adeval.scorer.pairs import Matrix, Pair, PairSet

Vectors = Mapping[str, Matrix]


@dataclass(frozen=True)
class Result:
    scorer: LinearScorer
    train_pairs: int
    accuracies: dict[str, Accuracy]
    # Median score gap of equally good versions, as a share of the gap after damage.
    control_gap: float | None
    margins: Matrix


def differences(pairs: Sequence[Pair], vectors: Vectors) -> Matrix:
    """One row per pair: features of the better ad minus those of the worse one."""
    better = np.array([vectors[p.better] for p in pairs], np.float64)
    return better - np.array([vectors[p.worse] for p in pairs], np.float64)


def new_kinds(training: Sequence[Pair], tested: Sequence[Pair], vectors: Vectors) -> Accuracy:
    """Accuracy on each kind of damage by a scorer that never saw that kind.

    This is the closest we get to damage outside our generator.
    """
    margins = np.zeros(len(tested))
    for kind in {pair.kind for pair in tested}:
        known = [pair for pair in training if pair.kind != kind]
        rows = [i for i, pair in enumerate(tested) if pair.kind == kind]
        scorer = train(differences(known, vectors), [p.brand_id for p in known], "")
        margins[rows] = scorer.score(differences([tested[i] for i in rows], vectors))
    return accuracy(margins, [pair.brand_id for pair in tested])


def run(pairs: Sequence[Pair], vectors: Vectors, features: str, source: str, split: str) -> Result:
    """Train on the training brands of one source, measure every source on `split`."""
    training = [p for p in pairs if p.split == "train" and p.source == source]
    tested = [p for p in pairs if p.split == split]
    if split == "train" or not training or not tested:
        raise ValueError(f"no {source} pairs to train on, or none to measure on {split}")
    scorer = train(differences(training, vectors), [p.brand_id for p in training], features)
    margins = scorer.score(differences(tested, vectors))
    accuracies = evaluate(tested, margins)
    damaged = [p for p in tested if p.source == "degraded"]
    if source == "degraded" and damaged and len({p.kind for p in training}) > 1:
        accuracies["degraded/kind not in training"] = new_kinds(training, damaged, vectors)
    gap = control_gap(tested, margins) if damaged else None
    return Result(scorer, len(training), accuracies, gap, margins)


def compare(data: PairSet, embeddings: Embeddings, source: str, split: str) -> dict[str, Result]:
    """The scorer on image embeddings, and the floor it has to beat."""
    vectors = dict(zip(embeddings.hashes, embeddings.vectors.astype(np.float64), strict=True))
    needed = {h for p in data.pairs for h in (p.better, p.worse)}
    if missing := needed - vectors.keys():
        raise ValueError(f"{len(missing)} of {len(needed)} images have no embedding")
    return {
        "scorer": run(data.pairs, vectors, embeddings.model, source, split),
        "noise": run(data.pairs, data.noise, "noise", source, split),
    }


def leads(data: PairSet, results: Mapping[str, Result], split: str) -> dict[str, tuple[float, ...]]:
    """Scorer minus noise floor per source of pairs. The interval should stay above 0."""
    tested = [p for p in data.pairs if p.split == split]
    found: dict[str, tuple[float, ...]] = {}
    for source in sorted({p.source for p in tested} - {"control"}):
        rows = [i for i, p in enumerate(tested) if p.source == source]
        found[source] = lead(
            results["scorer"].margins[rows],
            results["noise"].margins[rows],
            [tested[i] for i in rows],
        )
    return found


def as_metrics(
    results: Mapping[str, Result], found_leads: Mapping[str, tuple[float, ...]]
) -> dict[str, float]:
    """Flat numbers for the experiment log."""
    metrics: dict[str, float] = {}
    for name, result in results.items():
        metrics[f"{name}/train_pairs"] = result.train_pairs
        metrics[f"{name}/c"] = result.scorer.c
        if result.control_gap is not None:
            metrics[f"{name}/control_gap"] = result.control_gap
        for group, value in result.accuracies.items():
            for field in ("pairs", "brands", "value", "low", "high", "per_brand"):
                metrics[f"{name}/{group}/{field}"] = getattr(value, field)
    for source, (mean, low, high) in found_leads.items():
        metrics[f"lead/{source}"] = mean
        metrics[f"lead/{source}/low"], metrics[f"lead/{source}/high"] = low, high
    return metrics
