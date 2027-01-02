"""Convert detector and phrase-map outputs to measurements in the unpadded input image."""
import base64
import math

import numpy as np

from vqengine.images import GRID, SIZE
from vqengine.registry import prompt, spatial_names


def content_rect(shape):
    """Origin and dimensions of the content in the model's 16:9 canvas."""
    h, w = shape
    return (SIZE[1] - w) // 2, (SIZE[0] - h) // 2, w, h


def boxes_for(detected, phrase, threshold, shape):
    x, y, w, h = content_rect(shape)
    boxes = []
    for name, coords, score in zip(detected["text_labels"], detected["boxes"], detected["scores"], strict=True):
        if name != phrase or not math.isfinite(float(score)) or float(score) < threshold:
            continue
        if not all(math.isfinite(float(c)) for c in coords):
            continue
        left, top, right, bottom = map(float, coords)
        x0, y0 = max(0., (left - x) / w), max(0., (top - y) / h)
        x1, y1 = min(1., (right - x) / w), min(1., (bottom - y) / h)
        if x1 > x0 and y1 > y0:
            boxes.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "score": float(score)})
    return boxes


def unpad(grid, shape):
    """Resample the patch grid on the content rectangle, excluding cells centered in the bars."""
    x, y, w, h = content_rect(shape)
    grid = np.asarray(grid, dtype=np.uint8).reshape(GRID)

    def axis(start, length, size, n):
        left = math.ceil(start * n / size - .5)
        right = math.ceil((start + length) * n / size - .5)
        if right <= left:
            return [min(n - 1, int((start + length / 2) * n / size))]
        return range(left, right)

    return grid[np.ix_(axis(y, h, SIZE[0], GRID[0]), axis(x, w, SIZE[1], GRID[1]))]


def points_for(grid, threshold):
    """One peak per connected plateau of local maxima. Each point is a patch center."""
    height, width = grid.shape
    if grid.min() == grid.max():
        return []
    padded = np.pad(grid, 1)
    best = np.maximum.reduce([padded[y:y + height, x:x + width] for y in range(3) for x in range(3)])
    # Flood the whole plateau, including boundary cells next to higher scores. Looking
    # only at equal local maxima would return a spurious point in a flat background.
    remaining = {(int(y), int(x)) for y, x in np.argwhere(grid >= threshold * 255)}
    points = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        group = [seed]
        for y, x in group:
            for r in range(y - 1, y + 2):
                for c in range(x - 1, x + 2):
                    if (r, c) in remaining and grid[r, c] == grid[seed]:
                        remaining.remove((r, c))
                        group.append((r, c))
        if any(best[p] > grid[seed] for p in group):
            continue
        cy, cx = np.mean(group, axis=0)
        py, px = min(group, key=lambda p: (p[0] - cy) ** 2 + (p[1] - cx) ** 2)
        points.append({"x": (int(px) + .5) / width, "y": (int(py) + .5) / height, "score": int(grid[seed]) / 255})
    return sorted(points, key=lambda p: -p["score"])


def measure(engine, rows, result, shape):
    """Run at most one open-vocabulary detection per frame, even for several box prompts."""
    boxes, maps = spatial_names(rows)
    if result["empty"] or not (boxes or maps):
        return {}
    if boxes:
        floor = min(r.get("threshold", .3) for r in rows.values() if r["type"] == "boxes")
        # The upstream postprocessor uses a strict greater-than comparison. Retain
        # exact matches and apply the requested inclusive floor again in boxes_for.
        detections = engine.detect(float(np.nextafter(np.float32(floor), np.float32(0))))
    grids = {phrase: unpad(result["maps"][i], shape) for i, phrase in enumerate(maps)}
    readings = {}
    for key, row in rows.items():
        name = prompt(key, row)
        if row["type"] == "points":
            values = points_for(grids[name], row.get("threshold", .5))
        elif row["type"] == "boxes":
            values = boxes_for(detections, name, row.get("threshold", .3), shape)
        else:
            continue
        heat = None
        if row["heatmap"]:
            grid = grids[name]
            heat = {"w": grid.shape[1], "h": grid.shape[0], "cells": base64.b64encode(grid.tobytes()).decode("ascii")}
        readings[key] = values, heat
    return readings
