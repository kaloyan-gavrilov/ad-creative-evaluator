"""Embed a folder of images into one file, and load such a file into the database.

The two steps are separate so that the slow one can run on any machine with the images,
without a database. Vectors are keyed by the hash of the image file, not by ad: identical
creatives are embedded once.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Protocol

import numpy as np
import psycopg
from numpy.typing import NDArray
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif"}
BATCH_SIZE = 8
# The file is saved this often, so an interrupted run loses at most a few minutes.
SAVE_EVERY = 800


class ImageEncoder(Protocol):
    name: str

    def encode(self, images: Sequence[Image.Image]) -> NDArray[np.float32]: ...


@dataclass(frozen=True)
class Embeddings:
    model: str
    hashes: list[str]
    vectors: NDArray[np.float32]

    def __post_init__(self) -> None:
        if self.vectors.ndim != 2 or len(self.vectors) != len(self.hashes):
            raise ValueError("need exactly one vector per image")
        # Broken weights or a faulty GPU kernel give NaN or zeros. The comparison fails for both.
        if not np.all(np.abs(np.linalg.norm(self.vectors, axis=1) - 1) < 1e-3):
            raise ValueError("every vector must have length 1")

    def of_files(self, paths: Sequence[Path]) -> NDArray[np.float32]:
        """One row per file, in the given order. An image that was not embedded is an error."""
        rows = {sha256: row for row, sha256 in enumerate(self.hashes)}
        return self.vectors[[rows[file_hash(path)] for path in paths]]

    def save(self, path: Path) -> None:
        """Write a temporary file first, so a crash never damages the vectors already there."""
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as file:
            np.savez(file, model=self.model, hashes=np.array(self.hashes), vectors=self.vectors)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Embeddings":
        with np.load(path, allow_pickle=False) as data:
            return cls(str(data["model"]), data["hashes"].tolist(), data["vectors"])


def merge_embeddings(parts: Sequence[Embeddings]) -> Embeddings:
    """Several files as one, for example the real ads and the generated ones."""
    models = {part.model for part in parts}
    if len(models) != 1:
        raise ValueError(f"vectors of different models cannot be mixed: {sorted(models)}")
    rows = {h: v for part in parts for h, v in zip(part.hashes, part.vectors, strict=True)}
    return Embeddings(models.pop(), list(rows), np.stack(list(rows.values())))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_images(folder: Path) -> tuple[dict[str, Path], list[Path]]:
    """Search the folder and its subfolders.

    Returns one path per distinct image, by hash, and the files that cannot be decoded.
    """
    images: dict[str, Path] = {}
    unreadable = []
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES):
        content = path.read_bytes()
        try:
            with Image.open(BytesIO(content)) as image:
                image.load()
        except (OSError, SyntaxError, Image.DecompressionBombError):
            unreadable.append(path)
            continue
        images.setdefault(hashlib.sha256(content).hexdigest(), path)
    return images, unreadable


def open_rgb(path: Path) -> Image.Image:
    """Transparent areas become white, as on a page. A plain convert would make them black."""
    with Image.open(path) as image:
        if image.has_transparency_data:
            rgba = image.convert("RGBA")
            return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
        return image.convert("RGB")


def embed_images(encoder: ImageEncoder, images: dict[str, Path], output: Path) -> Embeddings:
    """Embed the images that `output` does not have yet and add them to it.

    Running it again continues an interrupted run, and another folder extends the same file.
    """
    result = Embeddings.load(output) if output.exists() else None
    if result is not None and result.model != encoder.name:
        raise ValueError(f"{output} holds vectors of {result.model}, not {encoder.name}")
    known = set(result.hashes) if result else set()
    todo = [(sha256, path) for sha256, path in images.items() if sha256 not in known]
    print(f"{len(images) - len(todo)} images already embedded, {len(todo)} to do", flush=True)
    for start in range(0, len(todo), SAVE_EVERY):
        part = todo[start : start + SAVE_EVERY]
        hashes = [sha256 for sha256, _ in part]
        batches = [
            encoder.encode([open_rgb(path) for _, path in part[i : i + BATCH_SIZE]])
            for i in range(0, len(part), BATCH_SIZE)
        ]
        if result is not None:
            hashes = result.hashes + hashes
            batches.insert(0, result.vectors)
        result = Embeddings(encoder.name, hashes, np.concatenate(batches))
        result.save(output)
        print(f"{start + len(part)} of {len(todo)} images", flush=True)
    if result is None:
        raise ValueError("no readable images")
    return result


def store_embeddings(conn: psycopg.Connection, embeddings: Embeddings) -> int:
    """Add or update vectors, so several files can be loaded. Returns how many ads got one."""
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO image_embeddings
               SELECT ad_id, %s, %s::vector FROM ads WHERE image_sha256 = %s
               ON CONFLICT (ad_id, model) DO UPDATE SET embedding = EXCLUDED.embedding""",
            [
                (embeddings.model, json.dumps(vector.tolist()), sha256)
                for sha256, vector in zip(embeddings.hashes, embeddings.vectors, strict=True)
            ],
        )
        return cur.rowcount


def ads_without_embedding(conn: psycopg.Connection, model: str) -> list[str]:
    """Designed statics that still have no vector from this model."""
    rows = conn.execute(
        """SELECT ad_id FROM ads
           WHERE designed_static AND NOT EXISTS (
               SELECT FROM image_embeddings e WHERE e.ad_id = ads.ad_id AND e.model = %s)
           ORDER BY ad_id""",
        (model,),
    )
    return [row[0] for row in rows]
