"""Requests to the vision models, and what an answer costs."""

import base64
import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from adeval.teacher.labels import PROMPT, json_schema

MAX_SIDE = 1024
MAX_OUTPUT = 4000
TIMEOUT = 600
ATTEMPTS = 5


@dataclass(frozen=True)
class Teacher:
    """Prices are in dollars per million tokens, checked on 22 December 2026."""

    model: str
    provider: Literal["openai", "google"]
    price_in: float
    price_out: float


TEACHERS = {
    teacher.model: teacher
    for teacher in (
        Teacher("gpt-6-luna", "openai", 0.10, 0.50),
        Teacher("gpt-6.1-terra", "openai", 1.00, 5.00),
        # Flex tier: half price, slower. Google doubles this price on 1 January 2027.
        Teacher("gemini-3.8-flash", "google", 0.375, 1.875),
    )
}
GEMINI_PRICE_END = date(2027, 1, 1)


@dataclass(frozen=True)
class Answer:
    text: str
    tokens_in: int
    tokens_out: int


def check_price(teacher: Teacher, today: date) -> None:
    if teacher.provider == "google" and today >= GEMINI_PRICE_END:
        raise RuntimeError("the Gemini price changed on 1 January 2027, update TEACHERS")


def cost(teacher: Teacher, tokens_in: int, tokens_out: int) -> float:
    return (tokens_in * teacher.price_in + tokens_out * teacher.price_out) / 1e6


def encode_image(path: Path) -> tuple[str, tuple[int, int]]:
    """The image as base64 JPEG with the longer side at most MAX_SIDE, and its size."""
    with Image.open(path) as file:
        rgba = file.convert("RGBA")
    image = Image.new("RGB", rgba.size, "white")
    image.paste(rgba, mask=rgba.getchannel("A"))
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode(), image.size


def tokens_in(teacher: Teacher, size: tuple[int, int]) -> int:
    """Estimate, used to stay inside the budget. The bill uses the count from the reply."""
    # About 3 characters per token is on the safe side for English text and JSON.
    text = math.ceil(len(PROMPT + json.dumps(json_schema())) / 3)
    if teacher.provider == "google":
        return text + 1120
    return text + math.ceil(math.ceil(size[0] / 32) * math.ceil(size[1] / 32) * 1.2)


def build_request(teacher: Teacher, image: str) -> urllib.request.Request:
    body: dict[str, Any]
    if teacher.provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        key = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
        picture = {"url": f"data:image/jpeg;base64,{image}", "detail": "high"}
        body = {
            "model": teacher.model,
            "reasoning_effort": "low",
            "max_completion_tokens": MAX_OUTPUT,
            "messages": [
                {"role": "system", "content": PROMPT},
                {"role": "user", "content": [{"type": "image_url", "image_url": picture}]},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "ad_label", "strict": True, "schema": json_schema()},
            },
        }
    else:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{teacher.model}:generateContent"
        )
        key = {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}
        body = {
            "serviceTier": "flex",
            "systemInstruction": {"parts": [{"text": PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "inlineData": {"mimeType": "image/jpeg", "data": image},
                            "mediaResolution": {"level": "MEDIA_RESOLUTION_HIGH"},
                        }
                    ],
                }
            ],
            "generationConfig": {
                "maxOutputTokens": MAX_OUTPUT,
                "thinkingConfig": {"thinkingLevel": "LOW"},
                "responseFormat": {
                    "text": {"mimeType": "APPLICATION_JSON", "schema": json_schema()}
                },
            },
        }
    headers = {"Content-Type": "application/json", **key}
    return urllib.request.Request(url, json.dumps(body).encode(), headers)


def read_reply(teacher: Teacher, reply: dict[str, Any]) -> Answer:
    """A refused or cut off answer has an empty or broken text, but its tokens are still paid."""
    if teacher.provider == "openai":
        usage = reply["usage"]
        text = reply["choices"][0]["message"].get("content") or ""
        return Answer(text, usage["prompt_tokens"], usage["completion_tokens"])
    usage = reply["usageMetadata"]
    candidates = reply.get("candidates") or [{}]
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    out = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
    return Answer(text, usage["promptTokenCount"], out)


def ask(teacher: Teacher, image: str) -> Answer:
    request = build_request(teacher, image)
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as reply:
                return read_reply(teacher, json.load(reply))
        except urllib.error.HTTPError as error:
            # An account without credit also answers 429. Waiting does not help there.
            detail = error.read().decode(errors="replace")[:500]
            retry = error.code == 429 or error.code >= 500
            if attempt == ATTEMPTS - 1 or not retry or "insufficient_quota" in detail:
                raise RuntimeError(f"HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError):
            # A timed out request may have been billed, so it is not sent again and again.
            if attempt >= 1:
                raise
        time.sleep(5 * 2**attempt)
    raise AssertionError("unreachable")
