"""Typed view of the raw corpus files."""

import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

MetaId = Annotated[str, StringConstraints(pattern=r"^\d+$")]

# The other formats are catalog automation (DPA, DCO) or not normal ads (EVENT, PAGE_LIKE).
DESIGNED_FORMATS = frozenset({"IMAGE", "MULTI_IMAGES", "CAROUSEL"})


class RawAd(BaseModel):
    """One line of corpus.jsonl. Fields we do not use are ignored."""

    ad_archive_id: MetaId
    page_id: MetaId
    page_name: Annotated[str, StringConstraints(min_length=1)]
    page_like_count: Annotated[int, Field(ge=0)]
    page_categories: list[str]
    country: Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$")]
    segment: str
    display_format: str
    start_date: date
    end_date: date
    run_duration_days: int
    is_active: bool
    ad_text: str
    ad_title: str
    cta_type: str | None
    link_url: str | None
    image_path: str
    image_w: Annotated[int, Field(gt=0)]
    image_h: Annotated[int, Field(gt=0)]

    @property
    def designed_static(self) -> bool:
        return self.display_format in DESIGNED_FORMATS

    @property
    def image_file(self) -> str:
        """File name only: the raw path is absolute and valid on one machine."""
        return Path(self.image_path).name


class RunningDuration(BaseModel):
    days: Annotated[int, Field(ge=0)]


class ForeplayAd(BaseModel):
    """The fields we use of an ad object from the Foreplay API."""

    ad_id: MetaId
    display_format: str
    live: bool
    started_running: Annotated[int, Field(gt=0)]
    running_duration: RunningDuration
    description: str | None
    headline: str | None
    cta_type: str | None
    link_url: str | None


class RawVerdict(BaseModel):
    ad_archive_id: MetaId
    verdict: Literal["good", "bad", "skip"]


def read_jsonl(path: Path) -> Iterator[tuple[int, Any]]:
    """Yield (line number, parsed value). An unparseable line yields the JSONDecodeError."""
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                yield number, json.loads(line)
            except json.JSONDecodeError as error:
                yield number, error
