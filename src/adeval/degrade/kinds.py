"""The six ways an ad is damaged on purpose.

Every function makes two versions with the same tools. The degraded version damages the
design. The placebo version goes through the same editing but leaves the design as good as it
was. A scorer trained on (placebo, degraded) pairs cannot win by detecting that an image was
edited, because both were. A function returns None if the ad is not suitable.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image as Pil
from PIL import ImageDraw, ImageFont

from adeval.degrade.pixels import (
    Lettering,
    Mask,
    blend,
    cut_letters,
    erase,
    move_letters,
    quietest_spot,
)
from adeval.degrade.text_lines import Image, Line, brand_line

FONTS = sorted((Path(__file__).parent / "fonts").glob("*.ttf"))
# Damaging only the small print would not make the ad visibly worse.
MIN_MOVABLE_SHARE = 0.4
# Largest change of a colour value (out of 255) that nobody sees.
INVISIBLE = 16
# Cutting through a tiny line would not hurt the ad.
MIN_CROP_LINE_WIDTH = 0.2
# A crop must take at least this share of the main text line away.
MIN_CROPPED_TEXT = 0.12
# Added text may lie on a photo, but not on other text or on the busiest parts.
MAX_DETAIL_UNDER_TEXT = 40.0
LOUD_COLOURS = [(230, 30, 40), (255, 210, 0), (0, 160, 80), (20, 90, 220), (240, 60, 170)]


@dataclass(frozen=True)
class Ad:
    image: Image
    lines: list[Line]
    page_name: str = ""
    caption: str = ""
    letters: list[Lettering] = field(init=False)

    def __post_init__(self) -> None:
        found = [cut_letters(self.image, line) for line in self.lines]
        object.__setattr__(self, "letters", [item for item in found if item is not None])

    @property
    def side(self) -> int:
        return int(min(self.image.shape[:2]))

    @property
    def movable_share(self) -> float:
        """Share of the text area whose letters could be cut out."""
        area = sum(line.area for line in self.lines)
        return sum(item.line.area for item in self.letters) / area if area else 0.0


@dataclass(frozen=True)
class Versions:
    placebo: Image
    degraded: Image


def contrast_drop(ad: Ad, strength: float, rng: np.random.Generator) -> Versions | None:
    """Fade the text into its background. The placebo is a hardly visible change either way."""
    if not ad.letters or ad.movable_share < MIN_MOVABLE_SHARE:
        return None
    alpha = np.max([item.alpha for item in ad.letters], axis=0)
    empty = erase(ad.image, alpha)
    return Versions(
        placebo=blend(ad.image, empty, alpha * rng.choice([-0.06, 0.06])),
        degraded=blend(ad.image, empty, alpha * (0.55 + 0.3 * strength)),
    )


def _shift(
    ad: Ad, moves: list[tuple[Lettering, float, float, float]], rng: np.random.Generator
) -> Versions:
    """Move lettering for the degraded version. The placebo moves it by about one pixel.

    Lifting letters leaves a repaired hole. In the placebo the letters cover that hole again,
    so it gets the same repair in a calm empty area instead, if that leaves no visible mark.
    """
    alpha: Mask = np.max([item.alpha for item, *_ in moves], axis=0)
    degraded = placebo = erase(ad.image, alpha)
    for item, dx, dy, angle in moves:
        degraded = move_letters(degraded, ad.image, item, dx, dy, angle)
        nudge = rng.uniform(-1, 1, 2)
        placebo = move_letters(placebo, ad.image, item, nudge[0], nudge[1], 0)
        x, y, _ = quietest_spot(ad.image, ad.lines, item.line.width, item.line.height)
        elsewhere = np.roll(item.alpha, (y - item.line.y0, x - item.line.x0), axis=(0, 1))
        repaired = erase(placebo, elsewhere)
        if np.abs(repaired.astype(int) - placebo).max() <= INVISIBLE:
            placebo = repaired
    return Versions(placebo, degraded)


def misalignment(ad: Ad, strength: float, rng: np.random.Generator) -> Versions | None:
    """Push text lines out of their common edge and tilt them."""
    if len(ad.letters) < 3 or ad.movable_share < MIN_MOVABLE_SHARE:
        return None
    height, width = ad.image.shape[:2]
    moves = []
    side = rng.choice([-1, 1])
    for item in ad.letters:
        side = -side
        dx = side * rng.uniform(0.5, 1) * (0.05 + 0.07 * strength) * width
        dy = rng.uniform(-1, 1) * 0.02 * height
        # Stay inside the frame: cutting text off is a different kind of damage.
        dx = float(np.clip(dx, -item.line.x0, width - item.line.x1))
        dy = float(np.clip(dy, -item.line.y0, height - item.line.y1))
        moves.append((item, dx, dy, rng.uniform(-1, 1) * (2 + 4 * strength)))
    return _shift(ad, moves, rng)


def logo_move(ad: Ad, strength: float, rng: np.random.Generator) -> Versions | None:
    """Put the brand name on top of the largest other text."""
    brand = brand_line(ad.lines, ad.page_name)
    item = next((item for item in ad.letters if item.line == brand), None)
    others = [line for line in ad.lines if line != brand]
    if item is None or not others:
        return None
    target = max(others, key=lambda line: line.area)
    width = ad.image.shape[1]
    # At full strength the centres meet. Weaker versions overlap only a part of the text.
    offset = (1 - strength) * 0.5 * target.width * rng.choice([-1, 1])
    dx = (target.x0 + target.x1 - item.line.x0 - item.line.x1) / 2 + offset
    dy = (target.y0 + target.y1 - item.line.y0 - item.line.y1) / 2
    dx = float(np.clip(dx, -item.line.x0, width - item.line.x1))
    if np.hypot(dx, dy) < 0.05 * ad.side:
        return None
    return _shift(ad, [(item, dx, dy, 0)], rng)


def bad_crop(ad: Ad, strength: float, rng: np.random.Generator) -> Versions | None:
    """Zoom in so that the frame cuts through the main text."""
    if not ad.lines:
        return None
    height, width = ad.image.shape[:2]
    main = max(ad.lines, key=lambda line: line.area)
    if main.width < MIN_CROP_LINE_WIDTH * width:
        return None
    scale = 0.88 - 0.2 * strength
    crop_width, crop_height = round(width * scale), round(height * scale)
    lost = main.width * (0.2 + 0.3 * strength)
    # Cut into the text from the left or from the right, as far as the frame allows.
    from_left = min(round(main.x0 + lost), width - crop_width)
    from_right = max(round(main.x1 - lost), crop_width)
    lost_left, lost_right = from_left - main.x0, main.x1 - from_right
    if max(lost_left, lost_right) < MIN_CROPPED_TEXT * main.width:
        return None
    x = from_left if lost_left >= lost_right else from_right - crop_width
    middle = (main.y0 + main.y1) / 2 - crop_height / 2
    y = round(float(np.clip(middle, 0, height - crop_height)))
    degraded = ad.image[y : y + crop_height, x : x + crop_width]

    # The placebo loses 1% at each edge and is scaled down first, so both are equally soft.
    edge_x, edge_y = round(width * 0.01), round(height * 0.01)
    whole = ad.image[edge_y : height - edge_y, edge_x : width - edge_x]
    small = cv2.resize(whole, (crop_width, crop_height), interpolation=cv2.INTER_AREA)
    size = (width, height)
    return Versions(
        placebo=np.asarray(cv2.resize(small, size, interpolation=cv2.INTER_CUBIC), np.uint8),
        degraded=np.asarray(cv2.resize(degraded, size, interpolation=cv2.INTER_CUBIC), np.uint8),
    )


def _caption_words(caption: str) -> list[str]:
    """Words of the caption without links, contacts, numbers and emoji."""
    words = [w for w in caption.split() if not re.search(r"[@/\d]|www|\.\w", w)]
    return [w for w in words if re.fullmatch(r"[^\W_]+[.,!?:]?", w)]


def _write(image: Image, text: str, xy: tuple[int, int], font: ImageFont.FreeTypeFont) -> Image:
    """Write in black or white, whichever is easier to read at this place."""
    canvas = Pil.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = (int(v) for v in draw.textbbox(xy, text, font=font))
    below = image[max(0, y0) : y1, max(0, x0) : x1]
    colour = "black" if below.size and below.mean() > 128 else "white"
    draw.text(xy, text, font=font, fill=colour)
    return np.asarray(canvas, np.uint8)


def _wrap(words: list[str], font: ImageFont.FreeTypeFont, width: int, max_lines: int) -> str:
    rows = [""]
    for word in words:
        longer = f"{rows[-1]} {word}".strip()
        if font.getlength(longer) <= width:
            rows[-1] = longer
        elif len(rows) == max_lines:
            break
        else:
            rows.append(word)
    return "\n".join(rows)


def text_overload(ad: Ad, strength: float, rng: np.random.Generator) -> Versions | None:
    """Cram the caption onto the image. The placebo gets one line of small print."""
    words = _caption_words(ad.caption)
    if len(words) < 12:
        return None
    path = str(FONTS[rng.integers(len(FONTS))])
    width = ad.image.shape[1]

    small = ImageFont.truetype(path, max(9, round(0.026 * ad.side)))
    print_line = _wrap(words[:5], small, round(0.6 * width), 1)
    box = (round(small.getlength(print_line)), round(1.3 * small.size))
    x, y, detail = quietest_spot(ad.image, ad.lines, *box)
    if detail > MAX_DETAIL_UNDER_TEXT:
        return None
    placebo = _write(ad.image, print_line, (x, y), small)

    font = ImageFont.truetype(path, round((0.036 + 0.012 * strength) * ad.side))
    degraded, taken = ad.image, list(ad.lines)
    for block in range(3 + round(3 * strength)):
        start = (block * 11) % len(words)
        block_width = round(rng.uniform(0.3, 0.55) * width)
        text = _wrap((words[start:] + words)[:30], font, block_width, int(rng.integers(2, 5)))
        block_height = round(1.3 * font.size * (text.count("\n") + 1))
        x, y, detail = quietest_spot(ad.image, taken, block_width, block_height)
        if detail > MAX_DETAIL_UNDER_TEXT:
            continue
        degraded = _write(degraded, text, (x, y), font)
        taken.append(Line(x, y, x + block_width, y + block_height))
    if len(taken) < len(ad.lines) + 2:
        return None
    return Versions(placebo, degraded)


def _sticker(size: int, colour: tuple[int, int, int], rng: np.random.Generator) -> Pil.Image:
    """A loud badge, arrow or ring, drawn at 3x size for smooth edges."""
    big = size * 3
    sticker = Pil.new("RGBA", (big, big))
    draw = ImageDraw.Draw(sticker)
    shape = rng.choice(["burst", "arrow", "ring"])
    if shape == "burst":
        angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        radius = np.where(np.arange(32) % 2, 0.38, 0.5) * big
        points = np.stack([np.cos(angles), np.sin(angles)], 1) * radius[:, None] + big / 2
        draw.polygon([(float(x), float(y)) for x, y in points], fill=colour)
        font = ImageFont.truetype(str(FONTS[rng.integers(len(FONTS))]), big // 3)
        label = str(rng.choice(["%", "!", "NEW", "TOP"]))
        draw.text((big / 2, big / 2), label, font=font, fill="white", anchor="mm")
    elif shape == "arrow":
        outline = [(0, 0.35), (0.55, 0.35), (0.55, 0.1), (1, 0.5), (0.55, 0.9), (0.55, 0.65)]
        draw.polygon([(x * big, y * big) for x, y in [*outline, (0, 0.65)]], fill=colour)
    else:
        draw.ellipse(
            (big * 0.05, big * 0.05, big * 0.95, big * 0.95), outline=colour, width=big // 12
        )
    turned = sticker.rotate(float(rng.uniform(-35, 35)), Pil.Resampling.BICUBIC)
    return turned.resize((size, size), Pil.Resampling.LANCZOS)


def clutter(ad: Ad, strength: float, rng: np.random.Generator) -> Versions | None:
    """Scatter loud stickers over the ad. The placebo gets a small one in a calm corner."""
    height, width = ad.image.shape[:2]

    def colour() -> tuple[int, int, int]:
        return LOUD_COLOURS[rng.integers(len(LOUD_COLOURS))]

    small = round(0.09 * ad.side)
    placebo = Pil.fromarray(ad.image)
    one = _sticker(small, colour(), rng)
    x, y, _ = quietest_spot(ad.image, ad.lines, small, small)
    placebo.paste(one, (x, y), one)

    degraded = Pil.fromarray(ad.image)
    for _ in range(4 + round(5 * strength)):
        size = round(rng.uniform(0.12, 0.24) * ad.side)
        one = _sticker(size, colour(), rng)
        degraded.paste(
            one, (int(rng.integers(width - size)), int(rng.integers(height - size))), one
        )
    return Versions(np.asarray(placebo, np.uint8), np.asarray(degraded, np.uint8))


KINDS: dict[str, Callable[[Ad, float, np.random.Generator], Versions | None]] = {
    "logo_move": logo_move,
    "contrast_drop": contrast_drop,
    "text_overload": text_overload,
    "misalignment": misalignment,
    "bad_crop": bad_crop,
    "clutter": clutter,
}
