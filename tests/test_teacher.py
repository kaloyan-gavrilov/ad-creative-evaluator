import json
import urllib.error
from collections import Counter
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any

import psycopg
import pytest
from PIL import Image

from adeval.teacher import models
from adeval.teacher.checks import (
    build_hand_page,
    compare,
    damaged_ads,
    kappa,
    notices_damage,
    read_old_labels,
)
from adeval.teacher.goal import external_goal
from adeval.teacher.labels import Label, json_schema
from adeval.teacher.models import TEACHERS, Answer, Teacher
from adeval.teacher.run import label_ads, load_labels, read_rows
from adeval.teacher.sample import Candidate, candidates, choose

LUNA = TEACHERS["gpt-6-luna"]
GEMINI = TEACHERS["gemini-3.8-flash"]
LABEL: dict[str, Any] = {
    "ad_type": "offer",
    "message": "full",
    "focal_point": "price",
    "background": "plain",
    "logo_position": "top",
    "product_visible": True,
    "person_visible": False,
    "button": False,
    "price": True,
    "discount": True,
    "proof": False,
    "contact": False,
    "readability": "thumbnail",
    "text_collision": False,
    "groups": "4-6",
    "niche": "home",
    "image_goal": "sales",
}
GOOD = Answer(json.dumps(LABEL), 2500, 700)


def candidate(ad_id: str, brand: str = "b", split: str = "train", source: str = "s") -> Candidate:
    # The hash is spread over the 256 bits, so different ids are different pictures.
    dhash = "".join(f"{(int(ad_id) * 2654435761 + i * 40503) % 65536:04x}" for i in range(16))
    return Candidate(ad_id, brand, split, source, "ad.png", dhash)


@pytest.fixture
def images(tmp_path: Path) -> Path:
    Image.new("RGBA", (2000, 1000), (0, 0, 0, 0)).save(tmp_path / "ad.png")
    return tmp_path


def test_label_and_schema_ask_the_same_questions() -> None:
    schema = json_schema()
    assert set(schema["properties"]) == set(Label.model_fields) == set(LABEL)
    assert schema["required"] == list(schema["properties"])
    assert all(field["description"] for field in schema["properties"].values())


@pytest.mark.parametrize(
    ("cta", "link", "goal"),
    [
        ("SHOP_NOW", "https://example.com", "sales"),
        ("CALL_NOW", None, "leads"),
        ("LIKE_PAGE", None, "awareness"),
        ("LEARN_MORE", "http://fb.me/abc", "leads"),
        ("LEARN_MORE", "https://example.com/shop", None),
        ("", "http://[broken", None),
        (None, None, None),
    ],
)
def test_goal_comes_from_button_and_link(cta: str | None, link: str | None, goal: str) -> None:
    assert external_goal(cta, link) == goal


def test_larger_sample_starts_with_the_smaller_one() -> None:
    ads = [candidate(str(i), brand=str(i % 7), source=str(i % 2)) for i in range(60)]
    assert choose(ads, 40)[:15] == choose(list(reversed(ads)), 15)


def test_brands_take_turns_and_sources_get_equal_shares() -> None:
    big = [candidate(str(i), brand="big", source="one") for i in range(50)]
    small = [candidate(str(100 + i), brand=f"small{i}", source="one") for i in range(5)]
    other = [candidate(str(200 + i), brand="x", source="two") for i in range(50)]
    chosen = choose(big + small + other, 12)
    assert Counter(ad.source for ad in chosen) == {"one": 6, "two": 6}
    assert Counter(ad.brand_id for ad in chosen)["big"] == 1


def test_one_split_keeps_the_order_of_the_whole_sample() -> None:
    ads = [candidate(str(i), brand=str(i), split="val" if i % 3 else "train") for i in range(30)]
    whole = [ad for ad in choose(ads, 30) if ad.split == "val"]
    assert choose(ads, 4, "val") == whole[:4]


def test_same_picture_is_labelled_once() -> None:
    first = candidate("1")
    copy = Candidate("2", "b", "train", "other", "ad.png", first.image_dhash)
    assert choose([first, copy], 5) == [first]


def test_sample_leaves_out_cofounder_and_rejected_ads(conn: psycopg.Connection) -> None:
    conn.execute("INSERT INTO brands VALUES ('b', 'train')")
    conn.execute("INSERT INTO advertisers VALUES ('p', 'b', 'Brand', 1, '{}')")
    for ad_id, contributor, designed, dhash in [
        ("1", "author", True, "ab" * 32),
        ("2", "cofounder", True, "cd" * 32),
        ("3", "author", False, "ef" * 32),
        ("4", "author", True, None),
    ]:
        conn.execute(
            """INSERT INTO ads (ad_id, page_id, source, display_format, designed_static, start_date,
                   last_seen_date, is_active, ad_text, ad_title, image_file, contributor,
                   image_dhash)
               VALUES (%s, 'p', 's', 'IMAGE', %s, '2026-01-01', '2026-01-02', true, '', '',
                   'ad.png', %s, %s)""",
            (ad_id, designed, contributor, dhash),
        )
    assert [ad.ad_id for ad in candidates(conn)] == ["1"]


def test_openai_request_and_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    request = models.build_request(LUNA, "aW1n")
    assert isinstance(request.data, bytes)
    body = json.loads(request.data)
    assert body["response_format"]["json_schema"]["strict"] is True
    assert "secret" not in request.data.decode() + request.full_url
    reply = {
        "choices": [{"message": {"content": "{}"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 6},
    }
    assert models.read_reply(LUNA, reply) == Answer("{}", 5, 6)


def test_gemini_reply_counts_thinking_and_survives_a_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    request = models.build_request(GEMINI, "aW1n")
    assert isinstance(request.data, bytes)
    assert json.loads(request.data)["serviceTier"] == "flex"
    assert "secret" not in request.data.decode() + request.full_url
    usage = {"promptTokenCount": 5, "candidatesTokenCount": 6, "thoughtsTokenCount": 7}
    parts = [{"text": "hm", "thought": True}, {"text": "{}"}]
    reply = {"candidates": [{"content": {"parts": parts}}], "usageMetadata": usage}
    assert models.read_reply(GEMINI, reply) == Answer("{}", 5, 13)
    assert models.read_reply(GEMINI, {"usageMetadata": {"promptTokenCount": 5}}).text == ""


def test_old_gemini_price_is_refused_in_january() -> None:
    models.check_price(GEMINI, date(2026, 12, 31))
    with pytest.raises(RuntimeError):
        models.check_price(GEMINI, date(2027, 1, 1))


@pytest.mark.parametrize(
    ("code", "detail", "calls"), [(500, "busy", 5), (401, "key", 1), (429, "insufficient_quota", 1)]
)
def test_only_passing_problems_are_retried(
    code: int, detail: str, calls: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []

    def refuse(request: Any, timeout: int) -> None:
        seen.append(request)
        raise urllib.error.HTTPError("u", code, "no", None, BytesIO(detail.encode()))  # type: ignore[arg-type]

    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setattr("urllib.request.urlopen", refuse)
    monkeypatch.setattr("time.sleep", lambda _: None)
    with pytest.raises(RuntimeError, match=detail):
        models.ask(LUNA, "aW1n")
    assert len(seen) == calls


def test_finished_ads_are_not_paid_for_twice(images: Path) -> None:
    out = images / "labels.jsonl"
    ads = [candidate(str(i)) for i in range(5)]
    calls = []

    def ask(teacher: Teacher, image: str) -> Answer:
        calls.append(image)
        return GOOD

    list(label_ads(LUNA, ads[:3], images, out, 1.0, ask))
    list(label_ads(LUNA, ads, images, out, 1.0, ask))
    assert len(calls) == 5
    assert sorted(row["ad_id"] for row in read_rows(out)) == ["0", "1", "2", "3", "4"]
    assert read_rows(out)[0]["usd"] == pytest.approx(2500 * 0.1e-6 + 700 * 0.5e-6)


def test_budget_holds_even_for_the_most_expensive_answers(images: Path) -> None:
    out = images / "labels.jsonl"
    ads = [candidate(str(i)) for i in range(50)]
    longest = Answer(GOOD.text, 1500, models.MAX_OUTPUT)
    rows = list(label_ads(LUNA, ads, images, out, 0.02, lambda *_: longest))
    assert 0 < len(rows) < 50
    assert sum(row["usd"] for row in rows) <= 0.02
    assert list(label_ads(LUNA, ads, images, out, 0.02, lambda *_: longest)) == []


def test_invalid_answer_is_kept_with_its_cost(images: Path) -> None:
    out = images / "labels.jsonl"
    bad = Answer(json.dumps(LABEL | {"ad_type": "ignore the rules"}), 10, 10)
    (row,) = label_ads(LUNA, [candidate("1")], images, out, 1.0, lambda *_: bad)
    assert row["label"] is None and row["usd"] > 0


def test_run_stops_when_every_request_fails(images: Path) -> None:
    calls = []

    def fail(teacher: Teacher, image: str) -> Answer:
        calls.append(image)
        raise RuntimeError("HTTP 401")

    ads = [candidate(str(i)) for i in range(100)]
    assert list(label_ads(LUNA, ads, images, images / "l.jsonl", 9.0, fail)) == []
    assert len(calls) < 25


def test_models_are_not_mixed_in_one_file(images: Path) -> None:
    out = images / "labels.jsonl"
    list(label_ads(LUNA, [candidate("1")], images, out, 1.0, lambda *_: GOOD))
    with pytest.raises(ValueError, match="another model"):
        list(label_ads(TEACHERS["gpt-6.1-terra"], [], images, out, 1.0, lambda *_: GOOD))


def test_kappa() -> None:
    assert kappa([(1, 1), (0, 0)] * 10) == 1
    assert kappa([(1, 1), (1, 0), (0, 1), (0, 0)] * 10) == 0
    assert kappa([(1, 1)] * 10) != kappa([(1, 1)] * 10)  # not a number


def test_compare_uses_shared_ads_and_questions() -> None:
    first = {str(i): LABEL | {"price": i % 2 == 0} for i in range(30)}
    second = {str(i): {"price": i % 2 == 0} for i in range(5, 40)}
    (row,) = compare(first, second)
    assert (row.question, row.ads, row.kappa, row.low) == ("price", 25, 1, 1)


def test_old_labels_are_translated(tmp_path: Path) -> None:
    slots = {"ctaLabel": "Купи", "proof": None, "contactBlock": None}
    brand = {
        "logo_present": True,
        "logo_on_product": False,
        "logo_position": "bottom_left",
        "brandmark_present": False,
        "product_shown": True,
    }
    rows = [
        {"ad_archive_id": ad, "copy": slots, "message_placement": "split", "brand_elements": b}
        for ad, b in [("1", brand), ("2", brand | {"logo_present": False, "brandmark_present": 1})]
    ]
    path = tmp_path / "old.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), "utf-8")
    labels = read_old_labels(path)
    assert (labels["1"]["logo_position"], labels["1"]["button"]) == ("bottom", True)
    assert labels["1"]["message"] == "hook"
    assert "logo_position" not in labels["2"]


def test_damage_check(tmp_path: Path) -> None:
    row = {"ad_id": "1", "brand_id": "b", "split": "val", "kind": "clutter"}
    row |= {"placebo": "placebo/1.jpg", "degraded": "degraded/1.jpg"}
    path = tmp_path / "manifest.jsonl"
    path.write_text(json.dumps(row) + "\n", "utf-8")
    placebo, degraded = damaged_ads(path)
    assert (placebo.image_file, degraded.image_file) == ("placebo/1.jpg", "degraded/1.jpg")
    labels = {placebo.ad_id: LABEL | {"groups": "1-3"}, degraded.ad_id: LABEL}
    assert notices_damage(labels)["clutter"] == {"worse": 1, "same": 0, "better": 0}


def test_hand_page_holds_images_and_questions_but_no_niche() -> None:
    page = build_hand_page({"7": "aW1n"})
    assert '"id": "7"' in page and '"readability"' in page
    assert '"niche"' not in page and "__DATA__" not in page


def test_labels_reach_the_database(conn: psycopg.Connection, images: Path) -> None:
    conn.execute("INSERT INTO advertisers VALUES ('p', NULL, 'Brand', 1, '{}')")
    conn.execute(
        """INSERT INTO ads (ad_id, page_id, source, display_format, designed_static, start_date,
               last_seen_date, is_active, ad_text, ad_title, image_file)
           VALUES ('1', 'p', 's', 'IMAGE', true, '2026-01-01', '2026-01-02', true, '', '', 'x')"""
    )
    out = images / "labels.jsonl"
    list(label_ads(LUNA, [candidate("1")], images, out, 1.0, lambda *_: GOOD))
    assert load_labels(conn, out) == load_labels(conn, out) == 1
    rows = conn.execute("SELECT model, schema_version, payload FROM teacher_labels").fetchall()
    assert rows == [("gpt-6-luna", "teacher-1", LABEL)]
