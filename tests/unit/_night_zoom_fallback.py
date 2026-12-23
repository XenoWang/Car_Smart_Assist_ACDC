"""Independent geometry references and paired accounting for night views."""

import math
from collections import Counter
from struct import pack, unpack

from test_night_safe_zoom import enumerate_pivot

STRIDES = (8, 16, 32)
ARMS = {"safe3": 3.0, "to2": 2.0, "to1_5": 1.5, "to1_25": 1.25}
ALL = ("whole", *ARMS)


def _f32(x):
    return unpack("f", pack("f", x))[0]


def stored_box(box):
    """Scalar reference for normalized float32 xywh and FP32 edge restoration."""
    edges = []
    for lo, hi in zip(box[:2], box[2:], strict=True):
        center = _f32(_f32((lo + hi) / 2304) * 1152)
        half = _f32(_f32((hi - lo) / 1152) * 1152) / 2
        edges.append((_f32(center - half), _f32(center + half)))
    return edges[0][0], edges[1][0], edges[0][1], edges[1][1]


def usable(box):
    x, y, r, b = box
    w, h = r - x, b - y
    return w > 2 and h > 2 and 0.01 < w / h < 100


def _starts(items, axis, scale):
    """Enumerate every integer output origin, not an envelope or interval solver."""
    size, pad = ((1152, 0), (648, 252))[axis]
    limit = int(size * scale) - size
    valid = []
    for offset in range(limit + 1):
        if all(
            (q["canvas"][axis] - pad) * scale >= offset
            and (q["canvas"][axis + 2] - pad) * scale <= offset + size
            for q in items
        ):
            valid.append(offset)
    return min(valid, key=lambda i: abs(2 * i - limit), default=None)


def oracle(items):
    """The older exhaustive two-scale oracle also checks the 3x pivot lattice."""
    pivot = enumerate_pivot(items)
    candidates = {3.0: None if pivot is None else (2 * pivot[0], 2 * pivot[1])}
    if not any(q["category"] in (0, 5) and q["raw_area"] < 64 for q in items):
        return {scale: None for scale in (3.0, 2.0, 1.5, 1.25)}
    for scale in (2.0, 1.5, 1.25):
        left, top = (_starts(items, axis, scale) for axis in (0, 1))
        candidates[scale] = None
        if left is None or top is None:
            continue
        for q in items:
            x, y, r, b = q["canvas"]
            box = (
                scale * x - left, scale * (y - 252) - top + 252,
                scale * r - left, scale * (b - 252) - top + 252,
            )
            if not usable(box) or not usable(stored_box(box)):
                break
        else:
            candidates[scale] = (left, top)
    return candidates


def expected_view(candidates, minimum):
    for scale in (3.0, 2.0, 1.5, 1.25):
        if scale >= minimum and candidates[scale] is not None:
            return (scale, *candidates[scale])
    return 1.0, 0, 0


def centers(box):
    """Enumerate axis coordinates, then count their Cartesian product at each stride."""
    if box is None:
        return [0, 0, 0]
    x, y, r, b = box
    result = []
    for stride in STRIDES:
        axis = range(stride // 2, 1152, stride)
        n = sum(min(p - x, r - p) > 1e-9 for p in axis)
        m = sum(min(p - y, b - p) > 1e-9 for p in axis)
        result.append(n * m)
    return result


def check_pixels(original, transformed, view):
    """Hand bilinear interpolation at corners, subpixel phases and interior points."""
    assert original.shape == transformed.shape == (3, 1152, 1152)
    assert (original[:, :252] == transformed[:, :252]).all()
    assert (original[:, 900:] == transformed[:, 900:]).all()
    if view.scale == 1:
        assert (original == transformed).all()
        return
    for col, row in (
        (0, 0), (1151, 0), (0, 647), (1151, 647), (1, 2), (5, 4), (7, 11),
        (172, 333), (575, 323), (576, 324), (1003, 511), (1149, 643),
    ):
        def neighbors(pos, offset, size):
            lo, hi = 0, size - 1
            if view.scale == 3:
                lo, hi = offset // 3, (offset + size) // 3 - 1
            loc = min(hi, max(lo, (pos + offset + 0.5) / view.scale - 0.5))
            i = math.floor(loc)
            return ((i, 1 - (loc - i)), (min(i + 1, hi), loc - i))

        for c in range(3):
            value = math.fsum(
                float(original[c, 252 + y, x]) * u * v
                for x, u in neighbors(col, view.left, 1152)
                for y, v in neighbors(row, view.top, 648)
            )
            assert abs(int(transformed[c, 252 + row, col]) - round(value)) <= 1


def compare(rows, before, after, field="effective", layer=None):
    """Loss of a whole supported object and loss of some points are different events."""
    seen = set()
    changes = Counter()
    for row in rows:
        key = (row["image"], row["raw_id"])
        if key in seen:
            raise ValueError("Repeated original identity")
        seen.add(key)
        numbers = []
        for arm in (before, after):
            counts = row[arm][field]
            if len(counts) != 3 or any(type(v) is not int or v < 0 for v in counts):
                raise ValueError("Invalid per-stride count")
            numbers.append(sum(counts) if layer is None else counts[layer])
        old, new = numbers
        if not old and new:
            changes["recovered"] += 1
            changes["from_filtered" if not row[before]["loaded"] else "from_no_center"] += 1
        elif old and not new:
            changes["lost_all"] += 1
        elif old and new:
            changes["retained"] += 1
            if new < old:
                changes["retained_fewer"] += 1
            elif new > old:
                changes["retained_more"] += 1
        else:
            changes["still_empty"] += 1
        changes["before_points"] += old
        changes["after_points"] += new
        changes["point_increase"] += max(0, new - old)
        changes["point_decrease"] += max(0, old - new)
    keys = (
        "recovered", "from_filtered", "from_no_center", "lost_all", "retained",
        "retained_fewer", "retained_more", "still_empty", "before_points", "after_points",
        "point_increase", "point_decrease",
    )
    return dict(
        boxes=len(seen),
        net_boxes=changes["recovered"] - changes["lost_all"],
        net_points=changes["after_points"] - changes["before_points"],
        **{k: changes[k] for k in keys},
    )
