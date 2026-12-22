"""One way to measure every scorer: does it prefer the better ad of a pair?

The input is one margin per pair, score(better) - score(worse). So the same code can measure a
trained scorer, the noise floor, a prompted model or a person.
"""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from adeval.scorer.pairs import Matrix, Pair

SEED = 20261222
RESAMPLES = 2000


@dataclass(frozen=True)
class Accuracy:
    """Share of pairs with the better ad on top, with a 95% interval."""

    pairs: int
    brands: int
    value: float
    low: float
    high: float
    # Mean of the accuracy of each brand, so that brands with many ads do not dominate.
    per_brand: float


def hits(margins: Matrix) -> Matrix:
    """1 right, 0 wrong, 0.5 for a tie."""
    values: Matrix = (np.sign(margins) + 1) / 2
    return values


def brand_interval(values: Matrix, brands: Sequence[str]) -> tuple[float, float]:
    """95% interval of the mean. Resamples brands: pairs of one brand are not independent."""
    _, index = np.unique(np.asarray(brands), return_inverse=True)
    sums, counts = np.bincount(index, values), np.bincount(index)
    rng = np.random.default_rng(SEED)
    drawn = rng.integers(0, len(sums), (RESAMPLES, len(sums)))
    means = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def accuracy(margins: Matrix, brands: Sequence[str]) -> Accuracy:
    if not np.isfinite(margins).all():
        raise ValueError("a margin is not a finite number")
    values = hits(margins)
    by_brand = defaultdict(list)
    for value, brand in zip(values, brands, strict=True):
        by_brand[brand].append(value)
    return Accuracy(
        len(values),
        len(by_brand),
        float(values.mean()),
        *brand_interval(values, brands),
        float(np.mean([np.mean(v) for v in by_brand.values()])),
    )


def strength_name(pair: Pair) -> str | None:
    if pair.strength is None:
        return None
    return "mild" if pair.strength < 0.65 else "strong"


def evaluate(pairs: Sequence[Pair], margins: Matrix) -> dict[str, Accuracy]:
    """Accuracy per source, and inside a source per kind and per strength of the damage."""
    if len(pairs) != len(margins):
        raise ValueError(f"{len(margins)} margins for {len(pairs)} pairs")
    groups: dict[str, list[int]] = defaultdict(list)
    names: list[Callable[[Pair], str | None]] = [lambda p: "all", lambda p: p.kind, strength_name]
    for i, pair in enumerate(pairs):
        for name in names:
            if (value := name(pair)) is not None:
                groups[f"{pair.source}/{value}"].append(i)
    return {
        name: accuracy(margins[rows], [pairs[i].brand_id for i in rows])
        for name, rows in sorted(groups.items())
    }


def lead(first: Matrix, second: Matrix, pairs: Sequence[Pair]) -> tuple[float, float, float]:
    """Accuracy of the first scorer minus the second on the same pairs, with its interval.

    Comparing pair by pair is sharper than looking at whether two intervals overlap.
    """
    difference: NDArray[np.float64] = hits(first) - hits(second)
    return float(difference.mean()), *brand_interval(difference, [p.brand_id for p in pairs])


def control_gap(pairs: Sequence[Pair], margins: Matrix) -> float:
    """Typical score gap between equally good versions, as a share of the gap after real damage.

    Near 0 is good. Near 1 means the scorer reacts to a harmless edit as much as to damage.
    """
    size = np.abs(margins)
    source = np.array([pair.source for pair in pairs])
    return float(np.median(size[source == "control"]) / np.median(size[source == "degraded"]))
