"""Small image operations shared by all degradations."""

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from adeval.degrade.text_lines import Image, Line

Mask = npt.NDArray[np.float32]

# Colour distance (Euclidean, 8-bit RGB) from the background at which a pixel is part of a letter.
MIN_LETTER_DISTANCE = 30
MIN_LETTER_CONTRAST = 60


@dataclass(frozen=True)
class Lettering:
    """The letters of one line, cut out of the ad. `alpha` covers the whole image."""

    line: Line
    alpha: Mask


def cut_letters(image: Image, line: Line) -> Lettering | None:
    """Separate the letters from their background.

    Works only on plain backgrounds. On a photo the "letters" run into the picture around
    them. Such lines return None: removing one would leave a smear, and the scorer would
    learn to look for the smear.
    """
    height, width = image.shape[:2]
    # The detector cuts tails and accents off, so look a bit further than its box.
    pad = 3 + line.height // 4
    x0, y0 = max(0, line.x0 - pad), max(0, line.y0 - pad)
    x1, y1 = min(width, line.x1 + pad), min(height, line.y1 + pad)
    patch = image[y0:y1, x0:x1].astype(np.float32)
    inside = np.zeros(patch.shape[:2], dtype=bool)
    inside[line.y0 - y0 : line.y1 - y0, line.x0 - x0 : line.x1 - x0] = True
    if inside.all():
        return None
    background = np.median(patch[~inside], axis=0)
    distance = np.linalg.norm(patch - background, axis=2)
    contrast = float(np.percentile(distance[inside], 95))
    if contrast < MIN_LETTER_CONTRAST:
        return None

    shapes = (distance > max(MIN_LETTER_DISTANCE, 0.2 * contrast)).astype(np.uint8)
    _, labels = cv2.connectedComponents(shapes)
    letters = np.isin(labels, np.setdiff1d(np.unique(labels[inside]), [0]))
    edge = np.concatenate([letters[0], letters[-1], letters[:, 0], letters[:, -1]])
    if edge.any() or not 0.03 < letters[inside].mean() < 0.7:
        return None
    soft = cv2.dilate(letters.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    alpha = np.zeros((height, width), dtype=np.float32)
    alpha[y0:y1, x0:x1] = np.clip(distance / contrast / 0.7, 0, 1) * soft
    return Lettering(line, alpha)


def erase(image: Image, alpha: Mask) -> Image:
    """Fill the masked pixels from their surroundings."""
    mask = cv2.dilate((alpha > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2)
    return np.asarray(cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA), dtype=np.uint8)


def blend(below: Image, above: Image, alpha: Mask) -> Image:
    weight = alpha[:, :, None]
    mixed = below * (1 - weight) + above * weight
    return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)


def move_letters(
    canvas: Image, source: Image, letters: Lettering, dx: float, dy: float, angle: float = 0
) -> Image:
    """Draw the letters of `source` on `canvas`, shifted and turned around their centre."""
    line = letters.line
    centre = ((line.x0 + line.x1) / 2, (line.y0 + line.y1) / 2)
    matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
    matrix[:, 2] += np.array([dx, dy])
    size = (canvas.shape[1], canvas.shape[0])
    pixels = cv2.warpAffine(source, matrix, size, flags=cv2.INTER_LINEAR)
    alpha = cv2.warpAffine(letters.alpha, matrix, size, flags=cv2.INTER_LINEAR)
    return blend(canvas, np.asarray(pixels, np.uint8), np.asarray(alpha, np.float32))


def quietest_spot(
    image: Image, taken: list[Line], width: int, height: int
) -> tuple[int, int, float]:
    """Calmest free area of this size: left, top and its mean detail per pixel.

    Pixels under `taken` lines count as very detailed, so they are used only if nothing is free.
    """
    rows, columns = image.shape[:2]
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    detail = np.abs(cv2.Laplacian(grey, cv2.CV_32F))
    for line in taken:
        detail[max(0, line.y0 - 4) : line.y1 + 4, max(0, line.x0 - 4) : line.x1 + 4] += 600
    total = cv2.integral(detail)
    margin = round(0.03 * min(rows, columns))
    ys = np.arange(margin, max(margin + 1, rows - height - margin), 4)
    xs = np.arange(margin, max(margin + 1, columns - width - margin), 4)
    bottom, right = np.minimum(ys + height, rows), np.minimum(xs + width, columns)
    cost = (
        total[np.ix_(bottom, right)]
        - total[np.ix_(ys, right)]
        - total[np.ix_(bottom, xs)]
        + total[np.ix_(ys, xs)]
    ) / (width * height)
    row, column = np.unravel_index(int(cost.argmin()), cost.shape)
    return int(xs[column]), int(ys[row]), float(cost[row, column])
