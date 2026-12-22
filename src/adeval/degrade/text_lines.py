"""Find the text lines of an ad and the one that carries the brand name."""

import re
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt
from rapidfuzz import fuzz

Image = npt.NDArray[np.uint8]

MIN_BRAND_LETTERS = 4
MIN_BRAND_MATCH = 88


@dataclass(frozen=True)
class Line:
    """Axis-aligned box in pixels, right and bottom edges excluded."""

    x0: int
    y0: int
    x1: int
    y1: int
    text: str = ""

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        return self.width * self.height


@cache
def _engine() -> Any:
    from rapidocr import RapidOCR

    # text_score 0 keeps lines the recogniser is unsure about. It does not know Cyrillic, but
    # the detector finds Cyrillic lines well, and here the position matters, not the wording.
    # One thread, because ads are processed in parallel.
    return RapidOCR(
        params={
            "Global.text_score": 0.0,
            "Global.log_level": "critical",
            "EngineConfig.onnxruntime.intra_op_num_threads": 1,
        }
    )


def find_lines(image: Image) -> list[Line]:
    """Text lines in reading order. `image` is RGB."""
    found = _engine()(image[:, :, ::-1])
    if found.boxes is None:
        return []
    height, width = image.shape[:2]
    lines = []
    for corners, text in zip(found.boxes, found.txts, strict=True):
        x0, y0 = np.floor(corners.min(axis=0)).astype(int)
        x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
        line = Line(max(0, int(x0)), max(0, int(y0)), min(width, int(x1)), min(height, int(y1)))
        if line.width > 0 and line.height > 0:
            lines.append(Line(line.x0, line.y0, line.x1, line.y1, text))
    return lines


def _letters(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())


def brand_line(lines: list[Line], page_name: str) -> Line | None:
    """The line that shows the brand name. Contact lines (web, e-mail) do not count.

    Only names in Latin letters can be found, because the recogniser cannot read Cyrillic.
    """
    name = _letters(page_name)
    matches = []
    for line in lines:
        text = _letters(line.text)
        if not MIN_BRAND_LETTERS <= len(text) <= len(name) + 2:
            continue
        if re.search(r"@|www|\.[a-z]{2,}$", line.text.casefold()):
            continue
        if fuzz.partial_ratio(text, name) >= MIN_BRAND_MATCH:
            matches.append(line)
    # The name can also be printed on the product. The logo is usually the largest one.
    return max(matches, key=lambda line: line.area, default=None)
