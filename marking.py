"""Выровнять надпись и проверить геометрию точечной маркировки."""

from functools import lru_cache

import cv2 as cv
import numpy as np


def bright_strokes(gray):
    return cv.subtract(gray, cv.blur(gray, (13, 13)))


def deskew(gray, dots=False):
    """Ищем угол, при котором яркие штрихи собираются в горизонтальные строки."""
    ink = bright_strokes(gray)
    cutoff = max(13, np.percentile(ink, 99.8) * 0.36)
    _, labels, stats, _ = cv.connectedComponentsWithStats(
        (ink > cutoff).astype("uint8")
    )
    _, _, width, height, area = stats.T
    limit, side = (45, 11) if dots else (350, 36)
    small = (area >= 4) & (area < limit) & (width < side) & (height < side)
    yy, xx = np.where(small[labels])
    if len(xx) < 60:
        return None

    stride = max(1, len(xx) // 6000)
    points = np.float32([xx[::stride], yy[::stride]])

    def alignment(degrees):
        theta = np.deg2rad(degrees)
        rows = np.array([-np.sin(theta), np.cos(theta)]) @ points
        bins = np.rint(rows / 2).astype(int)
        counts = np.bincount(bins - bins.min())
        return counts @ counts

    angle = max(range(-90, 90, 2), key=alignment)
    angle = max(np.arange(angle - 2, angle + 2, 0.2), key=alignment)
    matrix = cv.getRotationMatrix2D((0, 0), angle, 1)
    coords = matrix[:, :2] @ np.array([xx, yy])
    # Центр окна с наибольшим числом штрихов по каждой оси.
    centers = []
    for axis, span in zip(coords, (750, 170)):
        hist = np.bincount(axis.astype(int) + 2000, minlength=4000)
        centers.append(np.convolve(hist, np.ones(span), "same").argmax() - 2000)
    matrix[:, 2] = np.array([600, 190]) - centers
    crop = cv.warpAffine(
        gray, matrix, (1200, 380), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE
    )
    return crop, matrix


# Каждый элемент кодирует пять точек одной строки шрифта. 14 = 01110.
FONT = {
    "0": [14, 17, 17, 17, 17, 17, 14],
    "1": [4, 12, 4, 4, 4, 4, 14],
    "2": [14, 17, 1, 2, 4, 8, 31],
    "3": [30, 1, 1, 6, 1, 1, 30],
    "4": [2, 6, 10, 18, 31, 2, 2],
    "5": [31, 16, 30, 1, 1, 17, 14],
    "6": [2, 4, 8, 14, 17, 17, 14],
    "7": [31, 1, 2, 4, 8, 8, 8],
    "8": [14, 17, 17, 14, 17, 17, 14],
    "9": [14, 17, 17, 14, 2, 4, 8],
    "V": [17, 17, 17, 17, 10, 10, 4],
    "Z": [31, 1, 2, 4, 8, 16, 31],
}
# Плавка, два пробела, партия, три пробела, лист.
SLOTS = np.array([0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 15, 16])


@lru_cache(maxsize=4)
def templates(skew):
    glyphs = []
    for rows in FONT.values():
        mask = np.zeros((28, 18), np.float32)
        for i, row in enumerate(rows):
            for j in range(5):
                if row & (16 >> j):
                    x = 8.5 + (j - 2) * 2.65 + (i - 3) * skew
                    y = 13.5 + (i - 3) * 3.6
                    cv.circle(mask, (round(16 * x), round(16 * y)), 16, 1, -1, shift=4)
        glyphs.append(cv.GaussianBlur(mask, (7, 7), 0.97))
    return glyphs


def bands(ink):
    """Ищем семь ярких рядов с тёмными промежутками между ними."""
    hist = np.minimum(ink, 45).sum(axis=1).astype(float)
    hist -= cv.blur(hist[:, None], (1, 15)).ravel()
    peaks = []
    for height in range(23, 66):
        offsets = np.rint(np.linspace(-height / 2, height / 2, 7)).astype(int)
        gaps = np.rint((offsets[1:] + offsets[:-1]) / 2).astype(int)
        grid = sum(np.roll(hist, k) for k in offsets) - sum(
            np.roll(hist, k) for k in gaps
        )
        for _ in range(3):
            y = int(grid.argmax())
            if 40 < y < len(ink) - 40:
                peaks.append((grid[y], y, height))
            grid[max(0, y - 12) : y + 13] = -1
    chosen = []
    for _, y, height in sorted(peaks, reverse=True):
        if not any(abs(y - cy) < 8 and abs(height - ch) < 5 for cy, ch in chosen):
            chosen.append((y, height))
    return chosen[:8]


def match_line(responses):
    """Сравниваем положения всей строки, понижая оценку за печать в пробелах."""
    scores = responses.max(axis=1)
    digits = cv.dilate(scores[:10].max(0)[None, :], np.ones((1, 5), np.uint8))[0]
    letters = scores[10:].max(0)
    best = None
    for step in np.arange(16.5, 20, 0.25):
        offsets = np.rint(SLOTS * step).astype(int)
        width = len(digits) - offsets[-1]
        if width <= 0:
            continue
        total = letters[:width] * 2
        for skip in (6, 7, 12, 13, 14):
            dx = round(step * skip)
            total -= digits[dx : dx + width] * 0.40
        for dx in offsets[1:10]:
            total += digits[dx : dx + width]
        total += 0.5 * digits[offsets[10] : offsets[10] + width]
        pos = int(total.argmax())
        value = float(total[pos] / 11.5)
        if best is None or value > best[0]:
            best = value, pos + offsets, step
    if best is None:
        return None
    value, positions, step = best
    # Последнее поле смещается из-за перспективы.
    radius = round(0.68 * step)
    shifts = range(-radius, min(radius + 1, len(digits) - positions[-1]))

    def quality(shift):
        first, last = positions[-2:] + shift
        return digits[first] + max(0.35, digits[last]) - 0.004 * abs(shift)

    positions[-2:] += max(shifts, key=quality)
    return value, positions


def read_symbols(responses, positions):
    """Уточняем общую базовую линию и читаем символы по отдельности."""
    rows = []
    for x in positions[:10]:
        region = responses[:, :, max(0, x - 3) : x + 4]
        rows.append(region.max(axis=(0, 2)).argmax())
    middle = int(np.median(rows))
    scores = responses[:, max(0, middle - 2) : middle + 3, :].max(axis=1)
    chars, strengths = [], []
    for index, x in enumerate(positions):
        allowed = scores[10:] if index == 0 else scores[:10]
        peak = allowed[:, max(0, x - 4) : x + 5].max(axis=1)
        alphabet = "VZ" if index == 0 else "0123456789"
        chars.append(alphabet[peak.argmax()])
        strengths.append(float(peak.max()))
    if strengths[-1] < 0.40:
        chars.pop()
        strengths.pop()
    return "".join(chars), strengths, middle


def spacing_penalty(image, middle, positions):
    """У полей есть два пробела, у длинного номера заказа их нет."""
    profile = image[middle + 3 : middle + 25].mean(axis=0)
    spaces = [profile[positions[i] + 21 : positions[i + 1] - 3].mean() for i in (5, 9)]
    level = np.mean([profile[x : x + 18].mean() for x in positions[:10]])
    return 0.18 * np.mean(spaces) / max(1, level)


def dotted_fields(crop):
    ink = bright_strokes(crop)
    best = None
    for y, height in bands(ink):
        pad = max(38, round(height * 0.78))
        strip = ink[y - pad : y + pad + 1]
        if len(strip) != 2 * pad + 1:
            continue
        for ratio in (0.64, 0.73, 0.80, 0.88):
            scale = 18 / (height * ratio)
            resized = cv.resize(
                strip, None, fx=scale, fy=21.6 / height, interpolation=cv.INTER_AREA
            )
            image = cv.GaussianBlur(resized.astype("float32"), (5, 5), 0.65)
            energy = cv.blur(image, (18, 28))
            for skew in (-0.75, -0.45, 0.1):
                maps = np.array(
                    [
                        cv.matchTemplate(image, k, cv.TM_CCOEFF_NORMED)
                        for k in templates(skew)
                    ]
                )
                maps[
                    :, energy[14 : 14 + maps.shape[1], 9 : 9 + maps.shape[2]] < 1.5
                ] = 0
                match = match_line(maps)
                if not match or match[0] < 0.46:
                    continue
                raw, positions = match
                text, strengths, middle = read_symbols(maps, positions)
                if min(strengths) < 0.22:
                    continue
                value = 0.55 * raw + 0.45 * np.mean(strengths)
                value -= spacing_penalty(image, middle, positions)
                if best is None or value > best[0]:
                    best = (
                        value,
                        positions,
                        text,
                        strengths,
                        middle,
                        y - pad,
                        height,
                        scale,
                    )
    if not best or best[0] < 0.54:
        return None
    score, positions, text, strengths, middle, origin, height, scale = best
    if min(strengths) < 0.24 or np.mean(strengths) < 0.51:
        return None
    center = origin + (middle + 13.5) * height / 21.6
    top, bottom = center - height * 0.62, center + height * 0.62
    boxes = []
    for start, end in ((0, 5), (6, 9), (10, len(text) - 1)):
        left, right = positions[start] / scale, (positions[end] + 18) / scale
        boxes.append([[left, top], [right, top], [right, bottom], [left, bottom]])
    return float(score), text, strengths, boxes
