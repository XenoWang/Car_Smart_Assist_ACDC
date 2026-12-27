"""Diagnostic box errors. A record is one original target, never one anchor."""

from collections import defaultdict
from math import isfinite
from statistics import mean, median


def _box(value):
    lft, top, right, bottom = map(float, value)
    if not all(map(isfinite, (lft, top, right, bottom))) or lft >= right or top >= bottom:
        raise ValueError("Invalid half-open box")
    return lft, top, right, bottom


def errors(truth, prediction):
    x, y, r, b = _box(truth)
    u, v, s, t = _box(prediction)
    w, h = r - x, b - y
    return {
        "width": (s - u) / w,
        "above": (y - v) / h,
        "left": (x - u) / w,
        "right": (s - r) / w,
        "below": (t - b) / h,
        "cx": ((u - x) + (s - r)) / (2 * w),
        "cy": ((v - y) + (t - b)) / (2 * h),
    }


def positive_errors(truth, points, stride=None):
    """Take one median per GT. A missing group has no defined width or edge."""
    _box(truth)
    if len({p["anchor"] for p in points}) != len(points):
        raise ValueError("Duplicate assignment")
    if any(p["stride"] not in (8, 16, 32) or not 0 < p["soft"] <= 1 for p in points):
        raise ValueError("Expected positive assignments")
    rows = [errors(truth, p["decoded"]) for p in points if stride is None or p["stride"] == stride]
    return {k: median(r[k] for r in rows) for k in rows[0]} if rows else None


def match(targets, predictions, threshold):
    """Confidence first, stable ties, one prediction per target. No confidence retuning."""
    if not 0 < threshold <= 1:
        raise ValueError("Invalid IoU threshold")
    boxes = [_box(t["box"]) for t in targets]
    matched = {}
    for j in sorted(range(len(predictions)), key=lambda i: -predictions[i][4]):
        *corners, score, category = predictions[j]
        if not 0 <= score <= 1:
            raise ValueError("Invalid score")
        # Image clipping can collapse an entirely padded prediction to an edge.
        if corners[0] == corners[2] or corners[1] == corners[3]:
            continue
        x, y, r, b = _box(corners)
        best, chosen = -1, None
        for i, (u, v, s, t) in enumerate(boxes):
            if i in matched or category != targets[i]["class_id"]:
                continue
            area = max(0, min(r, s) - max(x, u)) * max(0, min(b, t) - max(y, v))
            iou = area / ((r - x) * (b - y) + (s - u) * (t - v) - area)
            if iou > best:
                best, chosen = iou, i
        if best >= threshold:
            matched[chosen] = j
    return matched


def describe(rows, metric, group="group"):
    """Missing target bounds are sensitivity limits, not a fitted confidence interval."""
    if metric not in ("width", "above"):
        raise ValueError("Unknown metric")
    center, clear, severe = (1, 1.2, 1.5) if metric == "width" else (0, 0.1, 0.2)
    seen, buckets = set(), defaultdict(list)
    for r in rows:
        token = (r["image"], r["raw_id"])
        if token in seen:
            raise ValueError("Repeated target")
        seen.add(token)
        values = buckets[r[group]]
        if r[metric] is not None:
            if not isfinite(r[metric]):
                raise ValueError("Nonfinite error")
            values.append(r[metric])
    values = [x for group_values in buckets.values() for x in group_values]
    valid = [v for v in buckets.values() if v]
    medians = [median(v) for v in valid]
    n, count = len(seen), len(values)
    positive = sum(x > center for x in values)
    return dict(
        total=n, valid=count, missing=n - count, groups=len(buckets), supported=len(valid),
        positive=positive, clear=sum(x >= clear for x in values), severe=sum(x >= severe for x in values),
        median=median(values) if count else None,
        group_median=median(medians) if valid else None,
        groups_positive=sum(x > center for x in medians),
        groups_clear=sum(x >= clear for x in medians),
        equal_rate=mean(mean(x > center for x in v) for v in valid) if valid else None,
        lower=positive / n if n else None, upper=(positive + n - count) / n if n else None,
    )
