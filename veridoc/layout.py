"""Lightweight geometric document analysis."""
import numpy as np
from PIL import Image
from scipy import ndimage


def skew_angle(image):
    sample = image.convert("L")
    sample.thumbnail((700, 700))
    data = np.asarray(sample)
    foreground = data < min(220, float(np.percentile(data, 20)) + 25)
    if foreground.mean() < 0.003 or foreground.mean() > 0.5:
        return 0.0
    angles = np.arange(-12, 13, 2)
    scores = []
    for angle in angles:
        rotated = ndimage.rotate(foreground, angle, reshape=False, order=0)
        scores.append(float(np.var(rotated.sum(axis=1))))
    best = int(np.argmax(scores))
    zero = list(angles).index(0)
    return float(angles[best]) if scores[best] > scores[zero] * 1.15 else 0.0


def reading_order(lines, width):
    """Find a central whitespace gutter and preserve full-width headers."""
    ordered = sorted(lines, key=lambda line: (line["bbox"][1], line["bbox"][0]))
    if len(lines) < 4:
        return ordered, 1
    candidates = np.linspace(width * 0.3, width * 0.7, 21)
    def split(gutter):
        left = [line for line in ordered if line["bbox"][2] < gutter - width * 0.02]
        right = [line for line in ordered if line["bbox"][0] > gutter + width * 0.02]
        crossing = [line for line in ordered if line not in left and line not in right]
        return left, right, crossing
    gutter = max(candidates, key=lambda value: min(len(split(value)[0]), len(split(value)[1])))
    left, right, crossing = split(gutter)
    if min(len(left), len(right)) < 2:
        return ordered, 1
    top = max(min(line["bbox"][1] for line in left), min(line["bbox"][1] for line in right))
    bottom = min(max(line["bbox"][3] for line in left), max(line["bbox"][3] for line in right))
    if top >= bottom or any(top < line["bbox"][1] < bottom for line in crossing):
        return ordered, 1
    headers = [line for line in crossing if line["bbox"][1] <= top]
    footers = [line for line in crossing if line not in headers]
    return headers + left + right + footers, 2


def _centers(mask):
    labels, count = ndimage.label(mask)
    return [int(np.mean(np.flatnonzero(labels == i))) for i in range(1, count + 1)]


def scanned_grid(image, lines):
    """Detect a ruled rectangular table; empty cells remain empty."""
    gray = np.asarray(image.convert("L"))
    dark = gray < 95
    xs = _centers(dark.mean(axis=0) > 0.45)
    ys = _centers(dark.mean(axis=1) > 0.45)
    if len(xs) < 3 or len(ys) < 3 or len(xs) > 40 or len(ys) > 80:
        return []
    cells = []
    for y0, y1 in zip(ys, ys[1:]):
        row = []
        for x0, x1 in zip(xs, xs[1:]):
            matches = []
            for line in lines:
                a, b, c, d = line["bbox"]
                if x0 < (a+c)/2 < x1 and y0 < (b+d)/2 < y1:
                    matches.append(line["text"])
            row.append(" ".join(matches))
        cells.append(row)
    return [{"bbox": [xs[0], ys[0], xs[-1], ys[-1]], "cells": cells,
             "method": "ruled_grid", "coordinate_system": "rendered_pixels"}]


def chart_marks(image):
    """Detect saturated rectangular marks and measure pixel heights."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    colored = (rgb.max(axis=2) - rgb.min(axis=2) > 80) & (rgb.min(axis=2) < 175)
    labels, count = ndimage.label(colored)
    marks = []
    for index, region in enumerate(ndimage.find_objects(labels), 1):
        if region is None:
            continue
        y, x = region
        w, h = x.stop-x.start, y.stop-y.start
        if w < 12 or h < 12 or w*h < 300:
            continue
        if np.mean(labels[region] == index) < 0.85:
            continue
        marks.append({"bbox": [x.start, y.start, x.stop, y.stop], "height_pixels": h})
    return sorted(marks, key=lambda item: item["bbox"][0])
