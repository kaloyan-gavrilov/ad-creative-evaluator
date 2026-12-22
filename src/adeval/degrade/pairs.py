"""Make degraded and placebo versions of the designed statics.

Every ad gives one row per suitable kind of damage, with three images: the original, a
placebo (edited, but still as good) and the degraded version. All three are saved with the
same JPEG settings, so compression does not tell them apart.
"""

import json
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import psycopg
from PIL import Image as Pil

from adeval.degrade.kinds import KINDS, Ad
from adeval.degrade.text_lines import Image, find_lines

SEED = 20261222
JPEG_QUALITY = 90
MIN_STRENGTH = 0.3
MANIFEST = "manifest.jsonl"


@dataclass(frozen=True)
class Source:
    ad_id: str
    brand_id: str
    split: str
    page_name: str
    caption: str
    image_file: str


@dataclass(frozen=True)
class Triple:
    """One manifest row. The three files are relative to the manifest."""

    ad_id: str
    brand_id: str
    split: str
    kind: str
    strength: float
    original: str
    placebo: str
    degraded: str


def load_sources(
    conn: psycopg.Connection, limit: int | None = None, cofounder: bool = False
) -> list[Source]:
    """Designed statics with a split, one ad per distinct image.

    The co-founder's ads are used only with `cofounder`, whose use still needs their consent.
    `limit` takes ads in the order of a hash, so a small run is a random sample.
    """
    rows = conn.execute(
        """SELECT ad_id, brand_id, split, page_name, ad_text, image_file FROM (
               SELECT DISTINCT ON (image_sha256) *
               FROM ads JOIN advertisers USING (page_id) JOIN brands USING (brand_id)
               WHERE designed_static AND image_sha256 IS NOT NULL AND split IS NOT NULL
                     AND (contributor = 'author' OR %s)
               ORDER BY image_sha256, ad_id COLLATE "C") AS distinct_images
           ORDER BY md5(ad_id), ad_id LIMIT %s""",
        (cofounder, limit),
    )
    return [Source(*row) for row in rows]


def _save(image: Image, folder: Path, name: str) -> str:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Pil.fromarray(image).save(path, "JPEG", quality=JPEG_QUALITY)
    return name


def degrade_ad(source: Source, image_dir: Path, output: Path) -> list[Triple]:
    cv2.setNumThreads(1)
    with Pil.open(image_dir / source.image_file) as file:
        image = np.asarray(file.convert("RGB"), np.uint8)
    ad = Ad(image, find_lines(image), source.page_name, source.caption)
    original = _save(image, output, f"original/{source.ad_id}.jpg")
    triples = []
    for number, (kind, make) in enumerate(KINDS.items()):
        # The seed depends only on the ad and the kind, so any subset gives the same images.
        rng = np.random.default_rng([SEED, int(source.ad_id), number])
        strength = float(rng.uniform(MIN_STRENGTH, 1))
        versions = make(ad, strength, rng)
        if versions is None:
            continue
        triples.append(
            Triple(
                ad_id=source.ad_id,
                brand_id=source.brand_id,
                split=source.split,
                kind=kind,
                strength=round(strength, 3),
                original=original,
                placebo=_save(versions.placebo, output, f"placebo/{kind}/{source.ad_id}.jpg"),
                degraded=_save(versions.degraded, output, f"degraded/{kind}/{source.ad_id}.jpg"),
            )
        )
    return triples


def degrade_all(
    sources: list[Source], image_dir: Path, output: Path, workers: int = 4
) -> list[Triple]:
    output.mkdir(parents=True, exist_ok=True)
    count = len(sources)
    # A forked copy of a process that already uses the OCR engine can hang, a new one cannot.
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        results = pool.map(degrade_ad, sources, [image_dir] * count, [output] * count)
        triples = [triple for result in results for triple in result]
    with (output / MANIFEST).open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(asdict(triple)) + "\n" for triple in triples)
    return triples


def read_manifest(folder: Path) -> Iterator[Triple]:
    with (folder / MANIFEST).open(encoding="utf-8") as file:
        for line in file:
            yield Triple(**json.loads(line))
