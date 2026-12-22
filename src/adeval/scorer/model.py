"""Pairwise scorer in the style of Bradley and Terry.

Every image x gets a score w * x. The chance that a beats b is sigmoid(score(a) - score(b)), so
training is a logistic regression on the difference of the two feature vectors. What both ads
share, such as product and photo, cancels out. There is no intercept: swapping the two ads must
give the opposite answer.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from adeval.scorer.pairs import Matrix

FOLDS = 5
# Smaller values pull the weights harder towards zero.
C_VALUES = tuple(10.0**power for power in range(-5, 3))


@dataclass(frozen=True)
class LinearScorer:
    features: str
    weights: Matrix
    c: float

    def score(self, features: Matrix) -> Matrix:
        """One score per row. Only differences mean something, the zero point is arbitrary."""
        scores: Matrix = features @ self.weights
        return scores

    def save(self, path: Path) -> None:
        with path.open("wb") as file:
            np.savez(file, features=self.features, weights=self.weights, c=self.c)

    @classmethod
    def load(cls, path: Path) -> "LinearScorer":
        with np.load(path, allow_pickle=False) as data:
            return cls(str(data["features"]), data["weights"], float(data["c"]))


def _fit(differences: Matrix, c: float) -> Matrix:
    # Both orders of every pair, because a classifier needs examples of both answers.
    x = np.concatenate([differences, -differences])
    y = np.repeat([1, 0], len(differences))
    model = LogisticRegression(C=c, fit_intercept=False, max_iter=5000).fit(x, y)
    weights: Matrix = model.coef_[0]
    return weights


def train(differences: Matrix, brands: Sequence[str], features: str) -> LinearScorer:
    """`differences` holds better minus worse. C is chosen on held-out training brands."""
    scale = np.sqrt((differences**2).mean(axis=0))
    scaled = differences / np.where(scale > 0, scale, 1)
    folds = list(GroupKFold(min(FOLDS, len(set(brands)))).split(scaled, groups=brands))

    def held_out_loss(c: float) -> float:
        margins = np.concatenate([scaled[test] @ _fit(scaled[fit], c) for fit, test in folds])
        return float(np.logaddexp(0, -margins).mean())  # minus log of sigmoid(margin)

    c = min(C_VALUES, key=held_out_loss)
    return LinearScorer(features, _fit(scaled, c) / np.where(scale > 0, scale, 1), c)
