"""Check every image file and store its hash, so identical creatives can be recognised."""

import hashlib
from io import BytesIO
from pathlib import Path

import psycopg
from PIL import Image

from adeval.corpus.quality import Issue, Severity

SOURCE = "images"


def check_image(path: Path, expected_size: tuple[int, int]) -> tuple[str | None, str | None]:
    """Return (sha256, problem). A file that cannot be decoded has no hash."""
    try:
        content = path.read_bytes()
        with Image.open(BytesIO(content)) as image:
            image.load()
            size = image.size
    except FileNotFoundError:
        return None, "missing_image"
    except (OSError, SyntaxError, Image.DecompressionBombError):
        return None, "unreadable_image"
    problem = None if size == expected_size else "size_mismatch"
    return hashlib.sha256(content).hexdigest(), problem


def scan_images(conn: psycopg.Connection, image_dir: Path) -> list[Issue]:
    hashes, issues = [], []
    query = "SELECT ad_id, image_file, image_width, image_height FROM ads ORDER BY ad_id"
    for ad_id, file, width, height in conn.execute(query).fetchall():
        sha256, problem = check_image(image_dir / file, (width, height))
        hashes.append((sha256, ad_id))
        if problem:
            severity: Severity = "error" if sha256 is None else "warning"
            issues.append(Issue(SOURCE, ad_id, problem, severity, file))
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany("UPDATE ads SET image_sha256 = %s WHERE ad_id = %s", hashes)
        cur.execute("DELETE FROM import_issues WHERE source = %s", (SOURCE,))
        cur.executemany(
            "INSERT INTO import_issues VALUES (%s, %s, %s, %s, %s)",
            [(i.source, i.record, i.check, i.severity, i.detail) for i in issues],
        )
    return issues
