from pathlib import Path

import psycopg
from PIL import Image

from adeval.corpus.images import check_image, scan_images


def save(path: Path, color: str = "red", size: tuple[int, int] = (40, 30)) -> None:
    Image.new("RGB", size, color).save(path)


def test_same_content_gives_same_hash(tmp_path: Path) -> None:
    save(tmp_path / "a.jpg")
    save(tmp_path / "b.jpg")
    save(tmp_path / "c.jpg", "blue")
    a, b, c = (check_image(tmp_path / f"{n}.jpg", (40, 30))[0] for n in "abc")
    assert a == b != c


def test_problems(tmp_path: Path) -> None:
    save(tmp_path / "ok.jpg")
    (tmp_path / "text.jpg").write_text("not an image")
    (tmp_path / "empty.jpg").write_bytes(b"")
    (tmp_path / "cut.jpg").write_bytes((tmp_path / "ok.jpg").read_bytes()[:300])
    assert check_image(tmp_path / "none.jpg", (40, 30)) == (None, "missing_image")
    for name in ("text", "empty", "cut"):
        assert check_image(tmp_path / f"{name}.jpg", (40, 30)) == (None, "unreadable_image")
    assert check_image(tmp_path / "ok.jpg", (30, 40))[1] == "size_mismatch"


def test_scan_stores_hash_and_issue(conn: psycopg.Connection, tmp_path: Path) -> None:
    conn.execute("INSERT INTO advertisers VALUES ('1', NULL, 'A', 0, '{}')")
    for ad_id in ("10", "11"):
        conn.execute(
            """INSERT INTO ads VALUES (%s, '1', 's', 'BG', 'x', 'IMAGE', true, '2026-01-01',
               '2026-01-02', true, '', '', NULL, NULL, %s, 40, 30)""",
            (ad_id, f"{ad_id}.jpg"),
        )
    save(tmp_path / "10.jpg")
    assert [i.check for i in scan_images(conn, tmp_path)] == ["missing_image"]
    stored = conn.execute("SELECT image_sha256 IS NULL FROM ads ORDER BY ad_id").fetchall()
    assert stored == [(False,), (True,)]
