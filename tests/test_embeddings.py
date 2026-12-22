from collections.abc import Sequence
from pathlib import Path

import numpy as np
import psycopg
import pytest
from numpy.typing import NDArray
from PIL import Image

from adeval.corpus.images import scan_images
from adeval.embeddings import (
    BATCH_SIZE,
    Embeddings,
    ads_without_embedding,
    embed_images,
    find_images,
    open_rgb,
    store_embeddings,
)


class ColorEncoder:
    """Stands in for the real encoder: the vector is the direction of the average color."""

    name = "color"

    def encode(self, images: Sequence[Image.Image]) -> NDArray[np.float32]:
        colors = np.stack([np.asarray(i, dtype=np.float32).mean(axis=(0, 1)) + 1 for i in images])
        result: NDArray[np.float32] = colors / np.linalg.norm(colors, axis=1, keepdims=True)
        return result


def save(path: Path, color: tuple[int, int, int]) -> None:
    Image.new("RGB", (40, 30), color).save(path)


def test_find_images_skips_copies_and_broken_files(tmp_path: Path) -> None:
    save(tmp_path / "a.jpg", (255, 0, 0))
    save(tmp_path / "b.jpg", (255, 0, 0))
    save(tmp_path / "c.PNG", (0, 0, 255))
    (tmp_path / "cut.jpg").write_bytes((tmp_path / "a.jpg").read_bytes()[:300])
    (tmp_path / "notes.txt").write_text("not an image")
    images, unreadable = find_images(tmp_path)
    assert [p.name for p in images.values()] == ["a.jpg", "c.PNG"]
    assert [p.name for p in unreadable] == ["cut.jpg"]


def test_transparent_pixels_become_white(tmp_path: Path) -> None:
    Image.new("RGBA", (4, 4), (0, 0, 0, 0)).save(tmp_path / "logo.png")
    assert open_rgb(tmp_path / "logo.png").getpixel((0, 0)) == (255, 255, 255)


def test_rows_stay_with_their_image_across_batches(tmp_path: Path) -> None:
    count = 2 * BATCH_SIZE + 1
    for i in range(count):
        save(tmp_path / f"{i:02}.png", (i * 10, 100, 50))
    images, _ = find_images(tmp_path)
    result = embed_images(ColorEncoder(), images, tmp_path / "e.npz")
    assert result.vectors.shape == (count, 3)
    for sha256, vector in zip(result.hashes, result.vectors, strict=True):
        expected = ColorEncoder().encode([open_rgb(images[sha256])])[0]
        assert np.allclose(vector, expected)


def test_vectors_of_files_in_subfolders(tmp_path: Path) -> None:
    red, copy, blue = tmp_path / "a.png", tmp_path / "x/y/a.png", tmp_path / "x/b.png"
    copy.parent.mkdir(parents=True)
    save(red, (255, 0, 0))
    save(copy, (255, 0, 0))
    save(blue, (0, 0, 255))
    result = embed_images(ColorEncoder(), find_images(tmp_path)[0], tmp_path / "e.npz")
    assert len(result.hashes) == 2
    vectors = result.of_files([blue, red, copy])
    assert np.array_equal(vectors[1], vectors[2])
    assert vectors[0].argmax() == 2
    save(blue, (0, 255, 0))  # changed after it was embedded
    with pytest.raises(KeyError):
        result.of_files([blue])


def test_second_run_embeds_only_new_images(tmp_path: Path) -> None:
    save(tmp_path / "a.png", (255, 0, 0))
    first = embed_images(ColorEncoder(), find_images(tmp_path)[0], tmp_path / "e.npz")
    save(tmp_path / "b.png", (0, 0, 255))

    class CountingEncoder(ColorEncoder):
        seen = 0

        def encode(self, images: Sequence[Image.Image]) -> NDArray[np.float32]:
            self.seen += len(images)
            return super().encode(images)

    encoder = CountingEncoder()
    second = embed_images(encoder, find_images(tmp_path)[0], tmp_path / "e.npz")
    assert encoder.seen == 1
    assert second.hashes[:1] == first.hashes
    assert Embeddings.load(tmp_path / "e.npz").hashes == second.hashes
    assert second.of_files([tmp_path / "b.png"])[0].argmax() == 2


def test_interrupted_run_keeps_finished_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("adeval.embeddings.SAVE_EVERY", 1)
    save(tmp_path / "a.png", (255, 0, 0))
    save(tmp_path / "b.png", (0, 0, 255))
    images = find_images(tmp_path)[0]
    (tmp_path / "b.png").unlink()
    with pytest.raises(FileNotFoundError):
        embed_images(ColorEncoder(), images, tmp_path / "e.npz")
    assert len(Embeddings.load(tmp_path / "e.npz").hashes) == 1


def test_vectors_of_two_models_are_not_mixed(tmp_path: Path) -> None:
    Embeddings("other", ["x"], np.eye(1, 3, dtype=np.float32)).save(tmp_path / "e.npz")
    save(tmp_path / "a.png", (255, 0, 0))
    with pytest.raises(ValueError, match="holds vectors of other"):
        embed_images(ColorEncoder(), find_images(tmp_path)[0], tmp_path / "e.npz")


def test_empty_folder_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no readable images"):
        embed_images(ColorEncoder(), find_images(tmp_path)[0], tmp_path / "e.npz")


def test_file_round_trip(tmp_path: Path) -> None:
    original = Embeddings("m", ["x", "y"], np.eye(2, 3, dtype=np.float32))
    original.save(tmp_path / "e.npz")
    loaded = Embeddings.load(tmp_path / "e.npz")
    assert (loaded.model, loaded.hashes) == ("m", ["x", "y"])
    assert np.array_equal(loaded.vectors, original.vectors)


@pytest.mark.parametrize("bad", [np.nan, 0.0, 2.0])
def test_broken_vectors_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="length 1"):
        Embeddings("m", ["x"], np.array([[bad, 0]], dtype=np.float32))


def test_missing_vector_is_rejected() -> None:
    with pytest.raises(ValueError, match="one vector per image"):
        Embeddings("m", ["x", "y"], np.eye(1, 3, dtype=np.float32))


def test_store(conn: psycopg.Connection, tmp_path: Path) -> None:
    """Ads 10 and 11 share an image, 12 has another one, 13 has no file."""
    save(tmp_path / "10.jpg", (255, 0, 0))
    save(tmp_path / "11.jpg", (255, 0, 0))
    save(tmp_path / "12.jpg", (0, 0, 255))
    conn.execute("INSERT INTO advertisers VALUES ('1', NULL, 'A', 0, '{}')")
    for ad_id in ("10", "11", "12", "13"):
        conn.execute(
            """INSERT INTO ads VALUES (%s, '1', 's', 'BG', 'x', 'IMAGE', true, '2026-01-01',
               '2026-01-02', true, '', '', NULL, NULL, %s, 40, 30)""",
            (ad_id, f"{ad_id}.jpg"),
        )
    scan_images(conn, tmp_path)
    embeddings = embed_images(ColorEncoder(), find_images(tmp_path)[0], tmp_path / "e.npz")
    assert len(embeddings.hashes) == 2

    for _ in range(2):  # loading the same file again changes nothing
        assert store_embeddings(conn, embeddings) == 3
    # A second file with other images must not remove the vectors of the first one.
    store_embeddings(conn, Embeddings("color", ["0" * 64], np.eye(1, 3, dtype=np.float32)))
    assert ads_without_embedding(conn, "color") == ["13"]
    assert ads_without_embedding(conn, "other") == ["10", "11", "12", "13"]
    distances = conn.execute(
        """SELECT b.ad_id, a.embedding <=> b.embedding
           FROM image_embeddings a JOIN image_embeddings b USING (model)
           WHERE a.ad_id = '10' AND b.ad_id <> '10' ORDER BY b.ad_id"""
    ).fetchall()
    assert distances[0] == ("11", pytest.approx(0, abs=1e-6))
    assert distances[1][1] > 0.5
