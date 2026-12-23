"""Collect the training and test pairs in one folder that needs neither database nor images.

The folder can be copied to Colab and holds three files:

pairs.jsonl  one `Pair` per line
noise.npz    noise statistics of every image in the pairs, for the floor of the scorer
meta.json    fingerprint of the split

Sources of pairs, never mixed in one number:

degraded   a placebo is better than the damaged version of the same ad
control    original and placebo of one ad. Equally good, so a good scorer has no preference
longevity  two ads of one campaign, the one that ran much longer counts as better. A stopped
           ad is not proof of a bad ad: the offer or the budget may have ended.
verdict    a real ad the author marked as worth imitating against one marked as not. The only
           source where a person judged real ads, but the two show different brands and offers.
judged     the author's choice between two real ads, half of them of one brand (judged.py)
"""

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import psycopg
from numpy.typing import NDArray
from PIL import Image

from adeval.degrade.pairs import read_manifest
from adeval.degrade.trace_check import noise_features
from adeval.embeddings import file_hash
from adeval.splits import same_pictures, split_fingerprint

PairSource = Literal["degraded", "control", "longevity", "verdict", "judged"]
Matrix = NDArray[np.float64]

# The longer ad must have run at least this many times as long, and this many days longer.
MIN_RUN_RATIO = 2
MIN_EXTRA_DAYS = 14


@dataclass(frozen=True)
class Pair:
    """Two images, named by the hash of the file. `better` is the label, not a measurement."""

    source: PairSource
    kind: str
    better: str
    worse: str
    brand_id: str
    split: str
    contributor: str
    strength: float | None = None


@dataclass(frozen=True)
class PairSet:
    pairs: list[Pair]
    noise: dict[str, Matrix]
    split_fingerprint: str

    def fingerprint(self) -> str:
        """Hash of the pairs. Two runs with the same value used the same training and test data."""
        lines = sorted(json.dumps(asdict(pair)) for pair in self.pairs)
        return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]

    def without_cofounder(self) -> "PairSet":
        return replace(self, pairs=[p for p in self.pairs if p.contributor == "author"])

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "pairs.jsonl").open("w", encoding="utf-8") as file:
            file.writelines(json.dumps(asdict(pair)) + "\n" for pair in self.pairs)
        hashes = sorted(self.noise)
        features = np.array([self.noise[h] for h in hashes])
        np.savez(folder / "noise.npz", hashes=np.array(hashes), features=features)
        (folder / "meta.json").write_text(json.dumps({"split": self.split_fingerprint}), "utf-8")

    @classmethod
    def load(cls, folder: Path) -> "PairSet":
        with (folder / "pairs.jsonl").open(encoding="utf-8") as file:
            pairs = [Pair(**json.loads(line)) for line in file]
        with np.load(folder / "noise.npz", allow_pickle=False) as data:
            noise = dict(zip(data["hashes"].tolist(), data["features"], strict=True))
        meta = json.loads((folder / "meta.json").read_text("utf-8"))
        return cls(pairs, noise, meta["split"])


@dataclass(frozen=True)
class Run:
    """How long one picture ran in a campaign. For a running ad `days` is a lower bound."""

    sha256: str
    dhash: str | None
    days: int
    active: bool
    contributor: str


def longest_runs(ads: Iterable[Run]) -> list[Run]:
    """One entry per picture: the same file can be used by several ads of a campaign."""
    best: dict[str, Run] = {}
    for ad in ads:
        known = best.get(ad.sha256, ad)
        best[ad.sha256] = Run(
            ad.sha256,
            ad.dhash,
            max(ad.days, known.days),
            ad.active or known.active,
            max(ad.contributor, known.contributor),  # "cofounder" wins over "author"
        )
    return sorted(best.values(), key=lambda run: (-run.days, run.sha256))


def compare_runs(ads: Iterable[Run]) -> list[tuple[Run, Run]]:
    """(longer, shorter) pairs of one campaign.

    Every stopped picture is compared once, with the longest-running one. All combinations
    would let a few large campaigns dominate.
    """
    runs = longest_runs(ads)
    pairs = []
    for shorter in runs:
        for longer in runs:
            if (
                shorter.active
                or longer.days < shorter.days * MIN_RUN_RATIO
                or longer.days < shorter.days + MIN_EXTRA_DAYS
            ):
                break  # The rest ran even less.
            if longer.dhash and shorter.dhash and same_pictures([longer.dhash, shorter.dhash]):
                continue
            pairs.append((longer, shorter))
            break
    return pairs


def longevity_pairs(conn: psycopg.Connection) -> list[Pair]:
    campaigns: dict[tuple[str, str, str], list[Run]] = defaultdict(list)
    for campaign, brand, split, *run in conn.execute(
        """SELECT campaign_id, brand_id, split, image_sha256, image_dhash,
                  last_seen_date - start_date, is_active, contributor
           FROM campaign_members JOIN ads USING (ad_id) JOIN advertisers USING (page_id)
                JOIN brands USING (brand_id)
           WHERE method = 'v1' AND image_sha256 IS NOT NULL
           ORDER BY campaign_id, ad_id"""
    ):
        campaigns[campaign, brand, split].append(Run(*run))
    return [
        Pair(
            "longevity",
            "still_running" if longer.active else "both_stopped",
            longer.sha256,
            shorter.sha256,
            brand,
            split,
            max(longer.contributor, shorter.contributor),
        )
        for (_, brand, split), ads in campaigns.items()
        for longer, shorter in compare_runs(ads)
    ]


def verdict_pairs(conn: psycopg.Connection) -> list[Pair]:
    """Good and bad ads of the same market segment and split. Every image is used at most once.

    `brand_id` is the brand of the good ad.
    """
    groups: dict[tuple[str, str, str], list[tuple[str, str]]] = defaultdict(list)
    for sha256, verdict, brand, split, segment in conn.execute(
        """SELECT DISTINCT ON (image_sha256) image_sha256, verdict, brand_id, split, segment
           FROM human_verdicts JOIN ads USING (ad_id) JOIN advertisers USING (page_id)
                JOIN brands USING (brand_id)
           WHERE verdict IN ('good', 'bad') AND image_sha256 IS NOT NULL
           ORDER BY image_sha256, ad_id"""
    ):
        # Rows come in the order of a hash, so pairing them in this order is a random draw.
        groups[split, segment, verdict].append((sha256, brand))
    pairs = []
    for (split, segment, verdict), good_ads in groups.items():
        if verdict == "good":
            bad_ads = groups.get((split, segment, "bad"), [])
            for (good, brand), (bad, _) in zip(good_ads, bad_ads, strict=False):
                pairs.append(Pair("verdict", segment, good, bad, brand, split, "author"))
    return pairs


def degraded_pairs(conn: psycopg.Connection, folder: Path) -> tuple[list[Pair], dict[str, Path]]:
    """Degraded and control pairs, and the file of every image.

    Brand and split come from the database, not from the manifest: loading more ads can merge
    brands and move them after the images were made.
    """
    owners: dict[str, tuple[str, str, str]] = {
        ad_id: (brand, split, contributor)
        for ad_id, brand, split, contributor in conn.execute(
            """SELECT ad_id, brand_id, split, contributor
               FROM ads JOIN advertisers USING (page_id) JOIN brands USING (brand_id)"""
        )
    }
    files: dict[str, Path] = {}
    hashes: dict[str, str] = {}

    def sha256(name: str) -> str:
        if name not in hashes:
            hashes[name] = file_hash(folder / name)
            files[hashes[name]] = folder / name
        return hashes[name]

    pairs = []
    for row in read_manifest(folder):
        original, placebo, degraded = map(sha256, (row.original, row.placebo, row.degraded))
        owner = owners[row.ad_id]
        pairs.append(Pair("degraded", row.kind, placebo, degraded, *owner, row.strength))
        pairs.append(Pair("control", row.kind, original, placebo, *owner, row.strength))
    return pairs, files


def _noise(files: Mapping[str, Path]) -> dict[str, Matrix]:
    noise = {}
    for sha256, path in files.items():
        with Image.open(path) as image:
            noise[sha256] = noise_features(np.asarray(image.convert("RGB"), np.uint8))
    return noise


def is_animated(path: Path) -> bool:
    with Image.open(path) as image:
        return bool(getattr(image, "is_animated", False))


def collect_pairs(
    conn: psycopg.Connection,
    image_dir: Path,
    degraded: Path | None = None,
    judged: Sequence[Pair] = (),
) -> PairSet:
    """`image_dir` holds the real ads, `degraded` is the output folder of `adeval degrade`.

    Animated ads are left out: the embedding shows only their first frame.
    """
    pairs = longevity_pairs(conn) + verdict_pairs(conn) + list(judged)
    used = {sha256 for pair in pairs for sha256 in (pair.better, pair.worse)}
    files = {
        sha256: image_dir / name
        for sha256, name in conn.execute(
            "SELECT image_sha256, min(image_file) FROM ads WHERE image_sha256 = ANY(%s) GROUP BY 1",
            (sorted(used),),
        )
    }
    animated = {sha256 for sha256, path in files.items() if is_animated(path)}
    pairs = [p for p in pairs if not {p.better, p.worse} & animated]
    files = {sha256: path for sha256, path in files.items() if sha256 not in animated}
    if degraded is not None:
        made, made_files = degraded_pairs(conn, degraded)
        pairs += made
        files |= made_files
    return PairSet(pairs, _noise(files), split_fingerprint(conn))
