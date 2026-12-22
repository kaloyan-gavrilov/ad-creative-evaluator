"""Check every image file and store its hashes, so repeated creatives can be recognised."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import psycopg
from PIL import Image

from adeval.corpus.quality import Issue, Severity

SOURCE = "images"
HASH_SIDE = 16


@dataclass(frozen=True)
class ImageCheck:
    sha256: str | None = None
    dhash: str | None = None
    size: tuple[int, int] | None = None
    problem: str | None = None


def difference_hash(image: Image.Image) -> str:
    """256 bits, one per comparison of neighbouring cells in a small grey version.

    Survives resizing and recompression, which change every byte of the file.
    """
    # Lets the JPEG decoder skip detail that the small version would lose anyway.
    image.draft("L", ((HASH_SIDE + 1) * 16, HASH_SIDE * 16))
    if image.mode not in ("L", "RGB"):
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    small = image.convert("L").resize((HASH_SIDE + 1, HASH_SIDE), Image.Resampling.BOX).tobytes()
    bits = 0
    for start in range(0, len(small), HASH_SIDE + 1):
        for x in range(start, start + HASH_SIDE):
            bits = bits << 1 | (small[x] > small[x + 1])
    return f"{bits:064x}"


def check_image(path: Path, expected_size: tuple[int, int] | None = None) -> ImageCheck:
    """A file that cannot be decoded has a problem and no hashes."""
    try:
        content = path.read_bytes()
        with Image.open(BytesIO(content)) as image:
            size = image.size
            dhash = difference_hash(image)
    except FileNotFoundError:
        return ImageCheck(problem="missing_image")
    except (OSError, SyntaxError, Image.DecompressionBombError):
        return ImageCheck(problem="unreadable_image")
    problem = None if expected_size in (None, size) else "size_mismatch"
    return ImageCheck(hashlib.sha256(content).hexdigest(), dhash, size, problem)


def scan_images(conn: psycopg.Connection, image_dir: Path) -> list[Issue]:
    rows = conn.execute(
        "SELECT ad_id, image_file, image_width, image_height FROM ads ORDER BY ad_id"
    ).fetchall()
    with ThreadPoolExecutor() as pool:
        checks = list(
            pool.map(
                lambda row: check_image(image_dir / row[1], (row[2], row[3]) if row[2] else None),
                rows,
            )
        )
    updates, issues = [], []
    for (ad_id, file, width, height), check in zip(rows, checks, strict=True):
        # Foreplay does not give the image size, so it is filled in from the file.
        size = (width, height) if width else check.size or (None, None)
        updates.append((check.sha256, check.dhash, *size, ad_id))
        if check.problem:
            severity: Severity = "error" if check.sha256 is None else "warning"
            issues.append(Issue(SOURCE, ad_id, check.problem, severity, file))
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            """UPDATE ads SET image_sha256 = %s, image_dhash = %s, image_width = %s,
                   image_height = %s WHERE ad_id = %s""",
            updates,
        )
        cur.execute("DELETE FROM import_issues WHERE source = %s", (SOURCE,))
        cur.executemany(
            "INSERT INTO import_issues VALUES (%s, %s, %s, %s, %s)",
            [(i.source, i.record, i.check, i.severity, i.detail) for i in issues],
        )
    return issues
