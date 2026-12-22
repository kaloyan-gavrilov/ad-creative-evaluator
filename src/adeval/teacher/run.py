"""Label a list of ads with one teacher model, inside a fixed budget."""

import json
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import psycopg
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from adeval.teacher.labels import VERSION, Label
from adeval.teacher.models import (
    MAX_OUTPUT,
    Answer,
    Teacher,
    ask,
    check_price,
    cost,
    encode_image,
    tokens_in,
)
from adeval.teacher.sample import Candidate

WORKERS = 8
MAX_FAILURES = 10
Row = dict[str, Any]
Ask = Callable[[Teacher, str], Answer]


def read_rows(path: Path) -> list[Row]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def label_ad(teacher: Teacher, ad: Candidate, image: str, ask: Ask) -> Row:
    answer = ask(teacher, image)
    row: Row = {
        "ad_id": ad.ad_id,
        "model": teacher.model,
        "version": VERSION,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tokens_in": answer.tokens_in,
        "tokens_out": answer.tokens_out,
        "usd": cost(teacher, answer.tokens_in, answer.tokens_out),
        "label": None,
    }
    try:
        row["label"] = Label.model_validate_json(answer.text).model_dump()
    except ValidationError as error:
        row["problem"] = f"{error.error_count()} invalid fields"
    return row


def label_ads(
    teacher: Teacher,
    ads: list[Candidate],
    image_dir: Path,
    out: Path,
    budget: float,
    ask: Ask = ask,
) -> Iterator[Row]:
    """Label the ads that `out` does not have yet and yield each new row.

    `budget` covers the whole file, earlier runs included. Before a request is sent, its highest
    possible cost is set aside, so the total cannot pass the budget.
    """
    check_price(teacher, date.today())
    rows = read_rows(out)
    if any((row["model"], row["version"]) != (teacher.model, VERSION) for row in rows):
        raise ValueError(f"{out} holds labels of another model or version")
    # An ad with an invalid answer was paid for too. It is not tried again.
    done = {row["ad_id"] for row in rows}
    spent = sum(row["usd"] for row in rows)
    todo = iter([ad for ad in ads if ad.ad_id not in done])
    running: dict[Future[Row], float] = {}
    failures = 0
    stopped = False
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as file, ThreadPoolExecutor(WORKERS) as pool:
        while True:
            while not stopped and len(running) < WORKERS and (ad := next(todo, None)):
                image, size = encode_image(image_dir / ad.image_file)
                highest = cost(teacher, tokens_in(teacher, size), MAX_OUTPUT)
                if spent + sum(running.values()) + highest > budget:
                    stopped = True
                    break
                running[pool.submit(label_ad, teacher, ad, image, ask)] = highest
            if not running:
                return
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                highest = running.pop(future)
                try:
                    row = future.result()
                except (RuntimeError, OSError) as error:
                    failures += 1
                    if isinstance(error, OSError):
                        spent += highest  # No reply, but the request may have been billed.
                    print(f"failed: {error}", flush=True)
                    # A wrong key or an empty account fails every time.
                    stopped = stopped or failures >= MAX_FAILURES
                    continue
                spent += row["usd"]
                file.write(json.dumps(row) + "\n")
                file.flush()
                yield row


def estimate(teacher: Teacher, sizes: list[tuple[int, int]], tokens_out: int) -> float:
    """Expected dollars for images of these sizes, sent at most MAX_SIDE large."""
    return sum(cost(teacher, tokens_in(teacher, size), tokens_out) for size in sizes)


def load_labels(conn: psycopg.Connection, path: Path) -> int:
    """Copy the valid labels into Postgres. Returns their number."""
    rows = [row for row in read_rows(path) if row["label"]]
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO teacher_labels VALUES (%s, %s, %s, 'training', %s)
               ON CONFLICT (ad_id, model, schema_version) DO UPDATE SET
                   payload = excluded.payload""",
            [(r["ad_id"], r["model"], f"teacher-{r['version']}", Jsonb(r["label"])) for r in rows],
        )
    return len(rows)
