"""Pull static ads of chosen brands from the Foreplay API.

Every ad returned costs one credit, so each reply is written to disk before anything else
happens and a finished brand is never requested again. The slices match the author's earlier
Foreplay research, which keeps the two pulls comparable. They are not a random sample.
"""

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

API = "https://public.api.foreplay.co"
IMAGE_HOST = "r2.foreplay.co"
STOPPED_SINCE = "2025-05-01"
MAX_SIDE = 1280
Params = dict[str, str | int]


@dataclass(frozen=True)
class Brand:
    name: str
    category: str
    foreplay_id: str
    page_id: str | None


@dataclass(frozen=True)
class Slice:
    name: str
    limit: int
    filters: tuple[tuple[str, str | int], ...]


SLICES = (
    Slice("live_longest", 25, (("live", "true"), ("order", "longest_running"))),
    Slice("live_newest", 10, (("live", "true"), ("order", "newest"))),
    Slice(
        "ended_longest",
        25,
        (("live", "false"), ("order", "longest_running"), ("start_date", STOPPED_SINCE)),
    ),
    Slice(
        "ended_short",
        15,
        (
            ("live", "false"),
            ("order", "newest"),
            ("start_date", STOPPED_SINCE),
            ("running_duration_max_days", 10),
        ),
    ),
)
BRAND_COST = sum(s.limit for s in SLICES)


class BudgetExceeded(RuntimeError):
    pass


class Client:
    """Foreplay API client that refuses a call which could exceed the credit budget."""

    def __init__(self, key: str, budget: int, ledger: Path) -> None:
        self._key = key
        self._budget = budget
        self._ledger = ledger
        self.spent = 0

    def ads(self, params: Params) -> list[dict[str, Any]]:
        if self.spent + int(params["limit"]) > self._budget:
            raise BudgetExceeded(f"spent {self.spent} of {self._budget} credits")
        url = f"{API}/api/brand/getAdsByBrandId?{urllib.parse.urlencode(params)}"
        # The key goes in a header, never in the URL, so it cannot end up in the ledger.
        request = urllib.request.Request(url, headers={"Authorization": self._key})
        body, headers = _open(request)
        reply = json.loads(body)
        ads: list[dict[str, Any]] = reply["data"]
        cost = int(headers.get("x-credit-cost") or len(ads))
        self.spent += cost
        entry = {"at": _now(), "params": params, "returned": len(ads), "cost": cost}
        with self._ledger.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")
        return ads


def load_brands(path: Path) -> list[Brand]:
    return [Brand(**item) for item in json.loads(path.read_text("utf-8"))]


def merge_slices(brand: Brand, slices: Iterable[tuple[str, list[dict[str, Any]]]]) -> list[Any]:
    """One record per Meta ad id, with every slice that returned it."""
    records: dict[str, dict[str, Any]] = {}
    for name, ads in slices:
        for ad in ads:
            if str(ad.get("display_format")).upper() != "IMAGE" or not ad.get("image"):
                continue
            known = records.get(str(ad["ad_id"]))
            if known:
                known["slices"].append(name)
            else:
                records[str(ad["ad_id"])] = {
                    "source": "foreplay",
                    "pulled_at": _now(),
                    "slices": [name],
                    "brand": asdict(brand),
                    "ad": ad,
                }
    return list(records.values())


def pull_brand(client: Client, brand: Brand, raw_dir: Path) -> int:
    """Pull all slices of one brand. Returns the number of different ads."""
    target = raw_dir / f"{brand.foreplay_id}.jsonl"
    if target.exists():
        return sum(1 for _ in target.open(encoding="utf-8"))
    parts = []
    for part in SLICES:
        saved = raw_dir / f"{brand.foreplay_id}.{part.name}.json"
        if not saved.exists():
            params: Params = {
                "brand_ids": brand.foreplay_id,
                "display_format": "image",
                "limit": part.limit,
                **dict(part.filters),
            }
            _write(saved, json.dumps(client.ads(params), ensure_ascii=False))
        parts.append((part.name, json.loads(saved.read_text("utf-8"))))
    records = merge_slices(brand, parts)
    _write(target, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    return len(records)


def shrink(content: bytes) -> tuple[bytes, tuple[int, int], tuple[int, int]]:
    """Return (JPEG no larger than MAX_SIDE, original size, saved size)."""
    with Image.open(BytesIO(content)) as file:
        original = file.size
        file.load()
        image: Image.Image = file
        if image.mode != "RGB":
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        out = BytesIO()
        image.save(out, "JPEG", quality=92)
        return out.getvalue(), original, image.size


def fetch_image(record: dict[str, Any], image_dir: Path) -> dict[str, Any]:
    """Save the image of one record and return its corpus line, with any problem noted."""
    ad = record["ad"]
    name = f"{ad['ad_id']}.jpg"
    line = {**record, "image_file": name, "problem": None}
    try:
        if not str(ad["ad_id"]).isdigit():
            raise ValueError("ad id is not a number")
        if urllib.parse.urlsplit(ad["image"]).hostname != IMAGE_HOST:
            raise ValueError("unexpected image host")
        content, _ = _open(urllib.request.Request(ad["image"]))
        data, original, saved = shrink(content)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return {**line, "image_file": None, "problem": f"{type(error).__name__}: {error}"}
    (image_dir / name).write_bytes(data)
    return {**line, "original_size": original, "image_w": saved[0], "image_h": saved[1]}


def pull(brands: list[Brand], out: Path, budget: int) -> Iterator[str]:
    """Pull every brand into `out` and yield one progress line per brand."""
    raw, images = out / "raw", out / "images"
    for folder in (raw, images):
        folder.mkdir(parents=True, exist_ok=True)
    client = Client(os.environ["FOREPLAY_API_KEY"], budget, out / "ledger.jsonl")
    for brand in brands:
        yield f"{brand.name}: {pull_brand(client, brand, raw)} ads, {client.spent} credits spent"
    records: dict[str, Any] = {}
    for brand in brands:
        for text in (raw / f"{brand.foreplay_id}.jsonl").open(encoding="utf-8"):
            record = json.loads(text)
            records.setdefault(str(record["ad"]["ad_id"]), record)
    with ThreadPoolExecutor(12) as pool:
        lines = list(pool.map(lambda r: fetch_image(r, images), records.values()))
    _write(out / "ads.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    failed = sum(line["problem"] is not None for line in lines)
    yield f"{len(lines)} ads, {failed} without an image, {client.spent} credits spent"


def _open(request: urllib.request.Request) -> tuple[bytes, Any]:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=90) as reply:
                return reply.read(), reply.headers
        except urllib.error.HTTPError as error:
            if attempt == 4 or (error.code != 429 and error.code < 500):
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 4:
                raise
        time.sleep(2 * 2**attempt)
    raise AssertionError("unreachable")


def _write(path: Path, text: str) -> None:
    """Write through a temporary file, so a crash never leaves half a file behind."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, "utf-8")
    temporary.replace(path)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
