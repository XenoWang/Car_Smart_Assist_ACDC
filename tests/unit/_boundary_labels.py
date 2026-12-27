"""Independent source-label checks and half-open box relations for frozen audits."""

import math

import numpy as np


def external_target(label, indexed, raw_id):
    """Cross-reference the original Scalabel record without treating index order as label ID."""
    categories = {
        "car": 0, "van": 0, "caravan": 0, "truck": 1, "bus": 2, "motor": 3,
        "motorcycle": 3, "bike": 4, "bicycle": 4, "pedestrian": 5, "person": 5,
        "rider": 6, "train": 7,
    }
    if (label["id"] != indexed["source_id"] or label["category"] != indexed["source_category"]
            or categories.get(label["category"]) != indexed["class_id"]):
        raise ValueError("Mismatched source label")
    rect = label["box2d"]
    x, y, r, b = (rect[k] for k in ("x1", "y1", "x2", "y2"))
    if not (0 <= x <= r <= 1280 and 0 <= y <= b <= 720 and x < 1280 and y < 720):
        raise ValueError("Outside native image")
    ends = [x, y, min(1280, r + 1), min(720, b + 1)]
    if ends != indexed["box"]:
        raise ValueError("Incorrect half-open endpoints")
    attributes = label.get("attributes") or {}
    flags = {key: attributes.get(key) for key in ("occluded", "truncated")}
    if any(v is not None and type(v) is not bool for v in flags.values()):
        raise ValueError("Invalid visibility flags")
    return dict(indexed, raw_id=raw_id, **flags)


def visible_extent(mask):
    """Return the half-open tight extent and count of foreground pixels."""
    if mask.ndim != 2 or not np.isin(mask, (0, 1)).all():
        raise ValueError("Expected a binary mask")
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError("Empty instance mask")
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1], len(x)


def with_neighbors(targets, width, height):
    """Record all intersections, including multiple potential counterparts.

    Pair fractions use the *current* rectangle's area. A shared edge has no
    area. Geometry does not alter, supply or impute the visibility flags.
    """
    if [t["raw_id"] for t in targets] != list(range(len(targets))):
        raise ValueError("Missing or reordered original annotations")
    for t in targets:
        x, y, r, b = t["box"]
        if not (0 <= x < r <= width and 0 <= y < b <= height and t["class_id"] in range(8)):
            raise ValueError("Invalid original rectangle or class")
    result = []
    for t in targets:
        if t["class_id"] not in (3, 6):
            result.append(dict(t))
            continue
        x, y, r, b = t["box"]
        counterpart = 9 - t["class_id"]
        pairs, others, fractions, gaps = [], [], [], []
        for u in targets:
            if u["raw_id"] == t["raw_id"]:
                continue
            a, v, c, d = u["box"]
            dx, dy = min(r, c) - max(x, a), min(b, d) - max(y, v)
            if u["class_id"] == counterpart:
                gaps.append(math.hypot(max(-dx, 0), max(-dy, 0)))
                if dx > 0 and dy > 0:
                    pairs.append(u["raw_id"])
                    fractions.append(dx * dy / ((r - x) * (b - y)))
            elif dx > 0 and dy > 0:
                others.append(u["class_id"])
        result.append(dict(
            t, edge=x == 0 or y == 0 or r == width or b == height,
            pair_ids=pairs, pair_count=len(pairs), pair_fraction=max(fractions, default=0.0),
            pair_gap=min(gaps, default=None), other_count=len(others), other_classes=others,
        ))
    return result
