import json
from pathlib import Path

import cv2
import numpy as np
import psycopg
import pytest

from adeval.degrade.judge import draw_questions, score_answers
from adeval.degrade.kinds import KINDS, Ad, _caption_words
from adeval.degrade.pairs import MANIFEST, Source, Triple, degrade_all, load_sources, read_manifest
from adeval.degrade.pixels import cut_letters, quietest_spot
from adeval.degrade.text_lines import Image, Line, brand_line, find_lines
from adeval.degrade.trace_check import check_traces

CAPTION = "Нова колекция кухни по поръчка с безплатен оглед и монтаж за целия град само сега"
BACKGROUND = (30, 60, 110)


def draw_ad(texts: tuple[str, ...] = ("ACME", "SUMMER SALE", "ALL KITCHENS", "ORDER NOW")) -> Image:
    image = np.full((600, 600, 3), BACKGROUND, np.uint8)
    for row, text in enumerate(texts):
        at = (60, 90 + 120 * row)
        cv2.putText(image, text, at, cv2.FONT_HERSHEY_DUPLEX, 1.6, (255, 255, 255), 3, cv2.LINE_AA)
    return image


@pytest.fixture(scope="module")
def ad() -> Ad:
    image = draw_ad()
    return Ad(image, find_lines(image), "Acme Kitchens", CAPTION)


def test_finds_text_and_brand(ad: Ad) -> None:
    assert len(ad.lines) == len(ad.letters) == 4
    brand = brand_line(ad.lines, ad.page_name)
    assert brand is not None and brand.text == "ACME"


def test_brand_ignores_contacts_and_prefers_the_logo() -> None:
    small, logo = Line(0, 0, 40, 10, "ACME"), Line(0, 20, 200, 60, "Acme")
    contacts = [Line(0, 70, 500, 200, t) for t in ("www.acme.bg", "acme.bg", "hi@acme.bg")]
    assert brand_line([small, logo, *contacts], "ACME Ltd") == logo
    assert brand_line(contacts, "ACME Ltd") is None
    assert brand_line([small], "") is None


@pytest.mark.parametrize("kind", KINDS)
def test_versions(ad: Ad, kind: str) -> None:
    before = ad.image.copy()
    first, second = (KINDS[kind](ad, 0.8, np.random.default_rng(1)) for _ in range(2))
    assert first is not None and second is not None
    assert np.array_equal(first.degraded, second.degraded)
    assert np.array_equal(first.placebo, second.placebo)
    assert np.array_equal(ad.image, before), "the original must not be changed in place"
    for version in (first.placebo, first.degraded):
        assert version.shape == ad.image.shape and version.dtype == np.uint8
        assert not np.array_equal(version, ad.image)
    if kind != "bad_crop":  # The crop placebo rescales the whole image.
        changed = [np.abs(v.astype(int) - before).mean() for v in (first.placebo, first.degraded)]
        assert changed[0] < changed[1] / 2


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", [(600, 600), (40, 40), (60, 600), (600, 60)])
def test_textless_and_tiny_images_do_not_crash(kind: str, shape: tuple[int, int]) -> None:
    noise = np.random.default_rng(0).integers(0, 255, (*shape, 3), np.uint8)
    for image in (noise, np.zeros_like(noise)):
        versions = KINDS[kind](Ad(image, [], "", CAPTION), 1.0, np.random.default_rng(0))
        assert versions is None or versions.degraded.shape == image.shape


def test_contrast_drop_fades_text(ad: Ad) -> None:
    versions = KINDS["contrast_drop"](ad, 1.0, np.random.default_rng(0))
    assert versions is not None
    assert versions.degraded.max() < 200 < versions.placebo.max()


def test_text_on_a_photo_is_not_cut_out() -> None:
    noise = np.random.default_rng(0).integers(0, 255, (200, 400, 3), np.uint8)
    cv2.putText(noise, "SALE", (60, 120), cv2.FONT_HERSHEY_DUPLEX, 2, (255, 255, 255), 5)
    assert cut_letters(noise, Line(55, 70, 230, 130)) is None


def test_quietest_spot_avoids_text() -> None:
    image = np.full((200, 200, 3), 100, np.uint8)
    x, _, detail = quietest_spot(image, [Line(0, 0, 100, 200)], 50, 50)
    assert x >= 100 and detail == 0


def test_caption_loses_contacts_and_emoji() -> None:
    text = "Обади се 🔥 0888123456 или виж www.site.bg shop.bg на a@b.bg сега!"
    assert _caption_words(text) == ["Обади", "се", "или", "виж", "на", "сега!"]


def test_files_do_not_depend_on_the_other_ads(tmp_path: Path) -> None:
    sources = []
    for ad_id, texts in (("1", ("ACME", "BIG SALE", "TODAY")), ("2", ("ACME", "NEW", "SHOES"))):
        cv2.imwrite(str(tmp_path / f"{ad_id}.jpg"), draw_ad(texts)[:, :, ::-1])
        sources.append(Source(ad_id, "b", "train", "Acme", CAPTION, f"{ad_id}.jpg"))
    both = degrade_all(sources, tmp_path, tmp_path / "both", workers=2)
    alone = degrade_all(sources[1:], tmp_path, tmp_path / "alone", workers=1)
    assert list(read_manifest(tmp_path / "both")) == both
    assert alone and [t for t in both if t.ad_id == "2"] == alone
    for triple in alone:
        for name in (triple.original, triple.placebo, triple.degraded):
            assert (tmp_path / "both" / name).read_bytes() == (
                tmp_path / "alone" / name
            ).read_bytes()


def triples(count: int, kind: str = "clutter") -> list[Triple]:
    return [
        Triple(str(i), f"brand{i}", "train", kind, 0.5, f"o{i}.jpg", f"p{i}.jpg", f"d{i}.jpg")
        for i in range(count)
    ]


def write_manifest(folder: Path, rows: list[Triple]) -> None:
    (folder / MANIFEST).write_text("\n".join(json.dumps(vars(row)) for row in rows))


def test_judge_answers_are_scored_against_the_hidden_side(tmp_path: Path) -> None:
    rows = triples(30)
    write_manifest(tmp_path, rows)
    questions = draw_questions(rows)
    assert len({q.placebo_left for q in questions}) == 2
    answers = ["left" if q.placebo_left else "right" for q in questions]
    assert score_answers(tmp_path, [*answers[:-1], None])["all vs degraded"].keys() == {
        "placebo_better"
    }
    with pytest.raises(ValueError):
        score_answers(tmp_path, ["same"])


def test_trace_check_finds_a_planted_trace(tmp_path: Path) -> None:
    """Placebo and degraded are equally noisy, the original is smooth."""
    rng = np.random.default_rng(0)
    rows = triples(30, "clutter") + triples(30, "bad_crop")
    write_manifest(tmp_path, rows)
    for row in rows[:30]:
        flat = np.full((64, 64, 3), 128, np.uint8)
        cv2.imwrite(str(tmp_path / row.original), flat)
        for name in (row.placebo, row.degraded):
            noisy = flat + rng.integers(0, 20, flat.shape, np.uint8)
            cv2.imwrite(str(tmp_path / name), noisy)
    result = check_traces(tmp_path)["all"]
    assert result["edit_visible"] == result["naive"] == 1
    assert result["controlled"] < 0.8


def test_sources_are_distinct_designed_statics(conn: psycopg.Connection) -> None:
    conn.execute("INSERT INTO brands VALUES ('1', 'train')")
    conn.execute("INSERT INTO advertisers VALUES ('1', '1', 'A', 0, '{}')")
    for ad_id, designed, sha256 in (
        ("10", True, "x"),
        ("11", True, "x"),
        ("12", True, "y"),
        ("13", False, "z"),
        ("14", True, None),
    ):
        conn.execute(
            """INSERT INTO ads VALUES (%s, '1', 's', 'BG', 'x', 'IMAGE', %s, '2026-01-01',
               '2026-01-02', true, '', '', NULL, NULL, 'f.jpg', 40, 30, %s)""",
            (ad_id, designed, sha256),
        )
    assert {source.ad_id for source in load_sources(conn)} == {"10", "12"}
    assert len(load_sources(conn, limit=1)) == 1
    conn.execute("UPDATE ads SET contributor = 'cofounder' WHERE ad_id = '10'")
    assert {source.ad_id for source in load_sources(conn)} == {"11", "12"}
    assert len(load_sources(conn, cofounder=True)) == 2
