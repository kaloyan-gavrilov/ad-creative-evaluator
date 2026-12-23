import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import psycopg
import pytest
from PIL import Image

from adeval.scorer.judged import (
    PLACEHOLDER_AD,
    Question,
    RealAd,
    Vectors,
    _Pool,
    build_page,
    draw_questions,
    fingerprint,
    judged_pairs,
    load_answers,
    load_questions,
    load_real_ads,
    load_vectors,
    save_questions,
    self_agreement,
    without_placeholders,
)


@pytest.fixture
def ads(tmp_path: Path) -> list[RealAd]:
    """100 brands per split and source with 4 ads each, in two categories."""
    Image.new("RGB", (30, 30)).save(tmp_path / "ad.jpg")
    frames = [Image.new("RGB", (30, 30), colour) for colour in ("red", "blue")]
    frames[0].save(tmp_path / "moving.gif", save_all=True, append_images=frames[1:])
    found = []
    for split in ("train", "val", "test"):
        for source in ("meta", "foreplay"):
            for number in range(400):
                brand = f"{split}-{source}-{number // 4}"
                file = "moving.gif" if number % 10 == 0 else "ad.jpg"
                name = f"{brand}-{number}"
                category = ("food", "cars")[number // 4 % 2]
                found.append(RealAd(name, name, None, brand, split, source, category, file))
    return found


def different(ads: list[RealAd]) -> Vectors:
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(len(ads), 64))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    by_name = sorted(ad.sha256 for ad in ads)
    return dict(zip(by_name, vectors, strict=True))


def test_placeholders_and_near_copies_are_left_out(tmp_path: Path) -> None:
    Image.new("RGB", (30, 30)).save(tmp_path / "ad.jpg")
    ads = [
        RealAd(name, name, None, "brand", "train", "meta", "food", "ad.jpg")
        for name in (PLACEHOLDER_AD, "copy", "a", "b", "c", "d")
    ]
    x, y, z = np.eye(3)
    vectors = {PLACEHOLDER_AD: x, "copy": x, "a": y, "b": y, "c": z, "d": z}
    left = without_placeholders(ads, vectors)
    assert [ad.ad_id for ad in left] == ["a", "b", "c", "d"]
    pool = _Pool(left, vectors, tmp_path, random.Random(0))
    for _ in range(2):
        drawn = pool.draw("train", "meta", "same_brand")
        assert drawn is not None
        assert vectors[drawn[0].sha256] @ vectors[drawn[1].sha256] == 0


def test_every_prefix_is_balanced_and_no_picture_is_used_twice(
    ads: list[RealAd], tmp_path: Path
) -> None:
    questions = draw_questions(ads, different(ads), tmp_path)
    by_id = {ad.ad_id: ad for ad in ads}
    assert len(questions) == 300
    new = [q for q in questions if q.repeats is None]
    used = Counter(ad_id for q in new for ad_id in (q.left, q.right))
    assert max(used.values()) == 1
    for q in new:
        a, b = by_id[q.left], by_id[q.right]
        assert (a.split, a.source, a.category) == (b.split, b.source, b.category)
        assert (a.brand_id == b.brand_id) == (q.kind == "same_brand")
        assert a.split == q.split
        assert "moving.gif" not in (a.image_file, b.image_file)
    for start in range(0, 300, 15):
        block = Counter(q.split for q in questions[start : start + 15] if q.repeats is None)
        assert block == {"train": 8, "val": 3, "test": 3}
    kinds = Counter((q.split, q.kind) for q in new[:140])
    assert abs(kinds["val", "same_brand"] - kinds["val", "same_category"]) <= 2


def test_repeats_swap_the_sides_and_come_much_later(ads: list[RealAd], tmp_path: Path) -> None:
    questions = draw_questions(ads, different(ads), tmp_path)
    repeats = [(at, q) for at, q in enumerate(questions) if q.repeats is not None]
    assert len(repeats) == 20
    for at, q in repeats:
        assert q.repeats is not None
        earlier = questions[q.repeats]
        assert (q.left, q.right) == (earlier.right, earlier.left)
        assert earlier.repeats is None
        assert at - q.repeats >= 14


def test_the_draw_is_fixed_and_running_out_is_an_error(ads: list[RealAd], tmp_path: Path) -> None:
    first = draw_questions(ads, different(ads), tmp_path, 30)
    assert first == draw_questions(ads[::-1], different(ads), tmp_path, 30)
    with pytest.raises(ValueError, match="no pair left"):
        draw_questions(ads[:8], different(ads), tmp_path)


def test_page_hides_ids_and_answers_must_match_the_sample(
    ads: list[RealAd], tmp_path: Path
) -> None:
    questions = draw_questions(ads, different(ads), tmp_path, 30)
    page = build_page(questions, ads, tmp_path)
    assert "__DATA__" not in page and "foreplay" not in page and "repeats" not in page
    save_questions(questions, tmp_path / "q.json")
    assert load_questions(tmp_path / "q.json") == questions
    answers = ["left", *[None] * 29]
    path = tmp_path / "a.json"
    path.write_text(json.dumps({"sample": fingerprint(questions), "answers": answers}))
    assert load_answers(path, questions) == answers
    with pytest.raises(ValueError, match="another sample"):
        load_answers(path, questions[::-1])


def test_self_agreement_ignores_undecided_repeats() -> None:
    first = Question("a", "b", "same_brand", "val")
    again = Question("b", "a", "same_brand", "val", repeats=0)
    assert self_agreement([first, again], ["left", "right"]) == (1, 1)
    assert self_agreement([first, again], ["left", "left"]) == (0, 1)
    assert self_agreement([first, again], ["left", "same"]) == (0, 0)


def test_loading_and_judged_pairs(conn: psycopg.Connection) -> None:
    conn.execute("INSERT INTO brands VALUES ('1', 'train'), ('2', 'val')")
    conn.execute("INSERT INTO advertisers VALUES ('1', '1', 'A', 0, '{Food}')")
    conn.execute("INSERT INTO advertisers VALUES ('2', '2', 'B', 0, '{Food}')")
    for ad_id, page, contributor in (
        ("10", "1", "author"),
        ("11", "1", "author"),
        ("12", "1", "cofounder"),
        ("13", "2", "author"),
        ("14", "1", "author"),
    ):
        conn.execute(
            """INSERT INTO ads (ad_id, page_id, source, display_format, designed_static, start_date,
                   last_seen_date, is_active, ad_text, ad_title, image_file, image_sha256,
                   contributor)
               VALUES (%s, %s, 'foreplay_november', 'IMAGE', true, '2026-01-01', '2026-01-02', true,
                       '', '', 'f.jpg', %s, %s)""",
            (ad_id, page, f"sha{ad_id}", contributor),
        )
    conn.execute("INSERT INTO human_verdicts VALUES ('14', 'author', 'good')")
    found = load_real_ads(conn)
    assert {ad.ad_id for ad in found} == {"10", "11", "13"}
    with pytest.raises(ValueError, match="0 embeddings for 3 ads"):
        load_vectors(conn, found)
    for ad in found:
        conn.execute("INSERT INTO image_embeddings VALUES (%s, 'm', '[0.6, 0.8]')", (ad.ad_id,))
    assert load_vectors(conn, found)["sha10"].tolist() == [0.6, 0.8]
    assert {(ad.source, ad.category) for ad in found} == {("foreplay", "food")}

    questions = [
        Question("10", "11", "same_brand", "train"),
        Question("11", "10", "same_brand", "train", repeats=0),
        Question("10", "13", "same_category", "train"),  # Now in two splits.
        Question("11", "10", "same_brand", "train"),
    ]
    pairs = judged_pairs(conn, questions, ["right", "left", "left", "same"])
    assert [(p.source, p.better, p.worse, p.split) for p in pairs] == [
        ("judged", "sha11", "sha10", "train")
    ]
