import json
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from adeval.corpus import foreplay
from adeval.corpus.foreplay import Brand, BudgetExceeded, Client

BRAND = Brand("Acme", "Cars", "abc", "1")


def ad(ad_id: str = "10", **changes: Any) -> dict[str, Any]:
    return {
        "ad_id": ad_id,
        "display_format": "IMAGE",
        "image": "https://r2.foreplay.co/x.jpg",
        **changes,
    }


def test_same_ad_from_two_slices_is_one_record() -> None:
    records = foreplay.merge_slices(BRAND, [("a", [ad()]), ("b", [ad(), ad("11")])])
    assert [(r["ad"]["ad_id"], r["slices"]) for r in records] == [("10", ["a", "b"]), ("11", ["b"])]


def test_videos_and_ads_without_image_are_dropped() -> None:
    ads = [ad(display_format="VIDEO"), ad("11", image=None)]
    assert foreplay.merge_slices(BRAND, [("a", ads)]) == []


def test_call_over_budget_is_never_sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(foreplay, "_open", lambda _: pytest.fail("a request was sent"))
    with pytest.raises(BudgetExceeded):
        Client("key", 5, tmp_path / "ledger.jsonl").ads({"limit": 6})


def test_pulled_brand_is_not_paid_for_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def reply(request: Any) -> tuple[bytes, dict[str, str]]:
        calls.append(request.full_url)
        return json.dumps({"data": [ad()]}).encode(), {"x-credit-cost": "1"}

    monkeypatch.setattr(foreplay, "_open", reply)
    client = Client("secret-key", 100, tmp_path / "ledger.jsonl")
    assert foreplay.pull_brand(client, BRAND, tmp_path) == 1
    assert foreplay.pull_brand(client, BRAND, tmp_path) == 1
    assert len(calls) == client.spent == len(foreplay.SLICES)
    assert "secret-key" not in (tmp_path / "ledger.jsonl").read_text()


def test_shrink_keeps_shape_and_fills_transparency_with_white() -> None:
    out = BytesIO()
    Image.new("RGBA", (2560, 1280), (0, 0, 0, 0)).save(out, "PNG")
    data, original, saved = foreplay.shrink(out.getvalue())
    assert (original, saved) == ((2560, 1280), (1280, 640))
    assert Image.open(BytesIO(data)).getpixel((5, 5)) == (255, 255, 255)


@pytest.mark.parametrize(
    "bad", [ad(image="https://example.com/x.jpg"), ad("../10"), ad(image="file:///etc/passwd")]
)
def test_unexpected_host_or_id_is_reported_not_fetched(
    bad: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(foreplay, "_open", lambda _: pytest.fail("a request was sent"))
    line = foreplay.fetch_image({"ad": bad}, tmp_path)
    assert line["problem"] and line["image_file"] is None


def test_broken_image_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(foreplay, "_open", lambda _: (b"not an image", {}))
    assert foreplay.fetch_image({"ad": ad()}, tmp_path)["problem"]
    assert list(tmp_path.iterdir()) == []
