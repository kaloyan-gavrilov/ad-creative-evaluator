"""Can the pairs be told apart by noise statistics instead of by design?

A small linear probe sees only how strong the finest detail of an image is and how visible
the JPEG blocks are. It knows nothing about layout, text or colour. One probe is trained on
all kinds of damage together, like the scorer will be, and tested on brands it has not seen.
The numbers say how often it picks the right image of a pair (0.5 is guessing):

- edit_visible: trained and tested on (original, placebo). The design is equally good, so
  anything above 0.5 is the shortcut that naive (original, degraded) pairs would teach.
- naive: trained and tested on (original, degraded).
- controlled: trained and tested on (placebo, degraded), the pairs meant for the scorer.
- new_kind: as controlled, but the tested kind of damage was left out of the training.

`controlled` does not have to be 0.5, because damage such as added text really changes the
fine detail. It is the floor: a scorer that does not beat it has learned nothing about design.
"""

from functools import cache
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image as Pil
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adeval.degrade.pairs import read_manifest
from adeval.degrade.text_lines import Image

Features = npt.NDArray[np.float64]
Labels = npt.NDArray[np.str_]
FOLDS = 5


def noise_features(image: Image) -> Features:
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    residual = grey.astype(np.float64) - cv2.medianBlur(grey, 3)
    laplacian = cv2.Laplacian(grey, cv2.CV_64F)
    rows, columns = (size // 8 * 8 for size in grey.shape)
    blocks = residual[:rows, :columns].reshape(rows // 8, 8, columns // 8, 8).std(axis=(1, 3))
    steps = np.abs(np.diff(grey.astype(np.float64), axis=1)).mean(axis=0)
    at_edges = np.arange(len(steps)) % 8 == 7
    blockiness = steps[at_edges].mean() / (steps[~at_edges].mean() + 1e-6)
    return np.array(
        [
            np.log1p(residual.std()),
            np.log1p(np.abs(residual).mean()),
            *np.log1p(np.percentile(blocks, [10, 25, 50, 75, 90])),
            (blocks == 0).mean(),
            np.log1p(laplacian.std()),
            np.log1p(np.median(np.abs(laplacian))),
            blockiness,
        ]
    )


def _hits(differences: Features, brands: Labels, kinds: Labels, new_kind: bool = False) -> Features:
    """1 where the probe picks the second image of a pair, 0 where it does not.

    `differences` holds the features of the second image minus the first. A brand is never in
    training and test at once.
    """
    hits = np.zeros(len(differences))
    for fit, held_out in GroupKFold(FOLDS).split(differences, groups=brands):
        for kind in np.unique(kinds[held_out]):
            train = differences[fit[kinds[fit] != kind] if new_kind else fit]
            # Both orders of every pair, so the probe cannot learn the position.
            x = np.concatenate([train, -train])
            y = np.repeat([1, 0], len(train))
            probe = make_pipeline(StandardScaler(), LogisticRegression())
            test = held_out[kinds[held_out] == kind]
            hits[test] = probe.fit(x, y).predict(differences[test])
    return hits


def check_traces(folder: Path) -> dict[str, dict[str, float]]:
    """Probe accuracy for every kind of damage, and "all" for the average pair."""

    @cache
    def features(name: str) -> Features:
        with Pil.open(folder / name) as file:
            return noise_features(np.asarray(file.convert("RGB"), np.uint8))

    triples = list(read_manifest(folder))
    original = np.stack([features(t.original) for t in triples])
    placebo = np.stack([features(t.placebo) for t in triples])
    degraded = np.stack([features(t.degraded) for t in triples])
    brands = np.array([t.brand_id for t in triples])
    kinds = np.array([t.kind for t in triples])

    hits = {
        "edit_visible": _hits(placebo - original, brands, kinds),
        "naive": _hits(degraded - original, brands, kinds),
        "controlled": _hits(degraded - placebo, brands, kinds),
        "new_kind": _hits(degraded - placebo, brands, kinds, new_kind=True),
    }
    chosen = {"all": np.ones(len(kinds), bool)} | {str(k): kinds == k for k in np.unique(kinds)}
    return {
        kind: {"pairs": float(rows.sum())} | {n: float(h[rows].mean()) for n, h in hits.items()}
        for kind, rows in chosen.items()
    }
