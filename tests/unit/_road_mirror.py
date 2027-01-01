"""Frozen mirror-window selection. No labels or masks enter this comparison."""

from math import isfinite
from numbers import Real

import numpy as np

from _road_views import _validate, window


ARMS = tuple("LSQTB")


def project(w, h, crop):
    """Translate the mirrored crop before reflecting its continuous endpoints."""
    left, top, right, bottom = window(w, h)
    _validate(crop, right - left, bottom - top)
    native = crop.copy()
    native[:, :4] += np.array([left, top, left, top], np.float32)
    native[:, :4:2] = int(w) - native[:, [2, 0]]
    return native


def _support(quality, i, both):
    row = quality.get(i) if isinstance(quality, dict) else None
    score = row.get("mean") if isinstance(row, dict) else None
    if (isinstance(score, bool) or not isinstance(score, Real)
            or not isfinite(score) or not 0 <= score <= 1):
        raise ValueError("Missing or invalid support mean")
    if both:
        views = row.get("views")
        if not isinstance(views, dict) or set(views) != {"base", "local"}:
            raise ValueError("Expected original full and local views")
        states = [v.get("status") if isinstance(v, dict) else None for v in views.values()]
        if any(s not in ("match", "missing", "outside") for s in states):
            raise ValueError("Invalid support status")
        if any(s != "match" for s in states):
            return None
    return float(score)


def _contact(a, b):
    return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]


def select(arm, w, h, base, crop, quality=None):
    """Rank only new obstacles. Never change a score or evict a base row."""
    if arm not in ARMS:
        raise ValueError("Unknown mirror arm")
    left, top, right, bottom = window(w, h)
    _validate(base, w, h)
    if (base[1:, 4] > base[:-1, 4]).any():
        raise ValueError("Expected a confidence-ordered base")
    native = project(w, h, crop)
    rejected, pool, kept = [], [], []
    for i, (x, y, r, b, score, label) in enumerate(native.tolist()):
        if label != 8:
            reason = "class"
        elif x >= r or y >= b:
            reason = "degenerate"
        elif x <= left or r >= right or y <= top or b >= bottom:
            reason = "edge"
        elif arm in "STB" and (r - x) * (b - y) * 960**2 >= 256 * max(int(w), int(h))**2:
            reason = "area"
        else:
            support = _support(quality, i, arm == "B") if arm in "QTB" else 0.
            if support is not None:
                pool.append((-support, -score, i))
                continue
            reason = "support"
        rejected.append(["mirror_local", i, reason])

    original = base[base[:, 5] == 8]
    for _, _, i in sorted(pool):
        if any(_contact(native[i], a) for a in original):
            reason = "base_contact"
        elif any(_contact(native[i], native[j]) for j in kept):
            reason = "new_contact"
        elif len(base) + len(kept) >= 100:
            reason = "capacity"
        else:
            kept.append(i)
            continue
        rejected.append(["mirror_local", i, reason])

    # Undo quality priority for the final score sort. Ties retain input order.
    kept.sort()
    origins = [["base", i] for i in range(len(base))] + [["mirror_local", i] for i in kept]
    merged = np.concatenate((base, native[kept]))
    order = np.argsort(-merged[:, 4], kind="stable")
    return merged[order], dict(origins=[origins[i] for i in order], rejected=rejected)
