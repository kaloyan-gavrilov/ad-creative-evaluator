from pathlib import Path

import psycopg
from PIL import Image

from adeval.corpus.images import ImageCheck, check_image, scan_images
from adeval.splits import MAX_HASH_DISTANCE


def save(path: Path, color: str = "red", size: tuple[int, int] = (40, 30)) -> None:
    Image.new("RGB", size, color).save(path)


def test_same_content_gives_same_hash(tmp_path: Path) -> None:
    save(tmp_path / "a.jpg")
    save(tmp_path / "b.jpg")
    save(tmp_path / "c.jpg", "blue")
    a, b, c = (check_image(tmp_path / f"{n}.jpg", (40, 30)).sha256 for n in "abc")
    assert a == b != c


def test_problems(tmp_path: Path) -> None:
    save(tmp_path / "ok.jpg")
    (tmp_path / "text.jpg").write_text("not an image")
    (tmp_path / "empty.jpg").write_bytes(b"")
    (tmp_path / "cut.jpg").write_bytes((tmp_path / "ok.jpg").read_bytes()[:300])
    assert check_image(tmp_path / "none.jpg", (40, 30)) == ImageCheck(problem="missing_image")
    for name in ("text", "empty", "cut"):
        broken = check_image(tmp_path / f"{name}.jpg", (40, 30))
        assert broken == ImageCheck(problem="unreadable_image")
    assert check_image(tmp_path / "ok.jpg", (30, 40)).problem == "size_mismatch"


def distance(a: ImageCheck, b: ImageCheck) -> int:
    assert a.dhash and b.dhash
    return (int(a.dhash, 16) ^ int(b.dhash, 16)).bit_count()


def test_difference_hash_survives_resizing_but_not_another_picture(tmp_path: Path) -> None:
    noise = Image.effect_noise((40, 40), 90).resize((800, 800), Image.Resampling.BICUBIC)
    noise.save(tmp_path / "large.png")
    noise.resize((600, 600)).save(tmp_path / "small.jpg", quality=80)
    Image.effect_noise((40, 40), 90).resize((800, 800)).save(tmp_path / "other.png")
    large, small, other = (
        check_image(tmp_path / n) for n in ("large.png", "small.jpg", "other.png")
    )
    assert large.sha256 != small.sha256
    assert distance(large, small) <= MAX_HASH_DISTANCE < distance(large, other)


def test_scan_fills_in_an_unknown_size(conn: psycopg.Connection, tmp_path: Path) -> None:
    conn.execute("INSERT INTO advertisers VALUES ('1', NULL, 'A', NULL, '{}')")
    conn.execute(
        """INSERT INTO ads VALUES ('10', '1', 's', NULL, NULL, 'IMAGE', true, '2026-01-01',
           '2026-01-02', true, '', '', NULL, NULL, '10.jpg', NULL, NULL)"""
    )
    save(tmp_path / "10.jpg")
    assert scan_images(conn, tmp_path) == []
    assert conn.execute("SELECT image_width, image_height FROM ads").fetchone() == (40, 30)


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
