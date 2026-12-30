"""Post-hoc classification context in native pixels. Never used by detection."""

from numbers import Integral

import numpy as np


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _instance(owners, gt):
    if (owners.ndim != 2 or not np.issubdtype(owners.dtype, np.integer)
            or not _integer(gt) or gt < 0):
        raise ValueError("Expected a native owner map and a nonnegative target index")
    return owners == gt


def contour(owners, gt):
    """Four-neighbor inner boundary of this instance, including frame edges."""
    body = _instance(owners, gt)
    rim = body.copy()
    rim[1:-1, 1:-1] &= ~(body[:-2, 1:-1] & body[2:, 1:-1]
                          & body[1:-1, :-2] & body[1:-1, 2:])
    return rim


def _rect(box):
    v = np.asarray(box, dtype=np.float64)
    if (v.shape != (4,) or not np.isfinite(v).all()
            or not (0 <= v[0] < v[2] <= 2048 and 0 <= v[1] < v[3] <= 1024)):
        raise ValueError("Expected a nonempty native rectangle")
    return np.ceil(v - .5).astype(np.intp)


def _cuts(offset, span, count, anchor):
    # Ceil(i * span/count - 1/2) without floating-point ambiguity at half pixels.
    i = np.arange(anchor - 2, anchor + 4)
    return offset + (2 * i * span + count - 1) // (2 * count)


def partition(owners, semantic, gt, edge, fragment, candidate, bounds, stride, y, x):
    """Report global coverage, then classify the 24 neighbors of the anchor.

    The same fragment defines piece/rest for both members of a pair. Mixed
    cells stay distinct. Foreign instances are counted even in target cells.
    """
    if (owners.shape != (1024, 2048) or semantic.shape != owners.shape
            or semantic.dtype != np.uint8 or edge.shape != owners.shape or edge.dtype != np.bool_):
        raise ValueError("Incompatible native maps")
    if (tuple(bounds) not in ((0, 0, 2048, 1024), (410, 205, 1638, 819))
            or not all(_integer(t) for t in (stride, y, x)) or stride not in (8, 16, 32)):
        raise ValueError("Unknown view or head level")
    stride, y, x = int(stride), int(y), int(x)
    h, w = 576 // stride, 1152 // stride
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("Anchor outside view")
    body = _instance(owners, gt)
    total_edge = int(np.count_nonzero(edge))
    if not total_edge or (edge & ~body).any():
        raise ValueError("Missing or foreign instance contour")
    fx, fy, fr, fb = _rect(fragment)
    cx, cy, cr, cb = _rect(candidate)
    stats = dict(edge_total=total_edge, edge_covered=int(np.count_nonzero(edge[cy:cb, cx:cr])),
                 fg_total=int(np.count_nonzero(body)), fg_covered=int(np.count_nonzero(body[cy:cb, cx:cr])),
                 fragment_edge=int(np.count_nonzero(edge[fy:fb, fx:fr])), other_cells=0, center_other=False)
    left, top, right, bottom = bounds
    xs = _cuts(left, right - left, w, x)
    ys = _cuts(top, bottom - top, h, y)
    zones = np.full((5, 5), "outside", dtype="<U7")
    for i in range(5):
        for j in range(5):
            if not (0 <= y + i - 2 < h and 0 <= x + j - 2 < w):
                continue
            l, r = xs[j:j + 2]
            t, b = ys[i:i + 2]
            area = np.s_[t:b, l:r]
            own = body[area]
            foreign = bool(((owners[area] >= 0) & ~own).any())
            if i == j == 2:
                zones[i, j] = "center"
                stats["center_other"] = foreign
                continue
            stats["other_cells"] += int(foreign)
            total = np.count_nonzero(edge[area])
            if total:
                inside = np.count_nonzero(edge[max(t, fy):min(b, fb), max(l, fx):min(r, fr)])
                zones[i, j] = "piece" if inside == total else "rest" if not inside else "mixed"
            elif own.any():
                zones[i, j] = "inner"
            elif (semantic[area] == 1).all():
                zones[i, j] = "road"
            else:
                zones[i, j] = "other"
    return stats, zones
