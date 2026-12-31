"""Frozen append-only comparison on postprocessed detections in native pixels."""

import numpy as np

from _road_views import _iou, _validate, window


ARMS = tuple("ENMUFXT")


def _partners(small, peer, left_ids, right_ids):
    """Only reciprocal singleton edges qualify. Do not resolve ties by score."""
    edges = _iou(small[left_ids], peer[right_ids]) >= .5
    unique = edges & (edges.sum(1)[:, None] == 1) & (edges.sum(0) == 1)
    return {left_ids[i]: right_ids[j] for i, j in np.argwhere(unique)}


def _touches(box, other):
    # Closed rectangles: even abutting boxes can each match half of one GT.
    return (box[0] <= other[2] and box[2] >= other[0]
            and box[1] <= other[3] and box[3] >= other[1])


def reserve(arm, w, h, base, small, flipped, mirror):
    """Add only isolated obstacles without modifying the base or its scores.

    All sources have already passed their locked per-view gates. Cropped
    predictions have undergone edge filtering before entering the mirror pool.
    """
    if arm not in ARMS:
        raise ValueError("Unknown reserve arm")
    window(w, h)  # Validate the two native dimensions.
    views = dict(small=small, flipped=flipped, mirror=mirror)
    for boxes in (base, *views.values()):
        _validate(boxes, w, h)
    if (base[1:, 4] > base[:-1, 4]).any():
        raise ValueError("Expected the original confidence-ordered base")
    origins = [["base", i] for i in range(len(base))]
    audit = dict(origins=origins, rejected=[], support=[])
    if arm == "E":
        return base.copy(), audit

    allowed = {"N": ("small",), "M": ("mirror",), "U": tuple(views)}.get(arm, ("small",))
    required = {"F": ("flipped",), "X": ("mirror",), "T": ("flipped", "mirror")}.get(arm, ())
    valid = {}
    for name in (*allowed, *required):
        valid[name] = []
        for i, (x, y, r, b, _, label) in enumerate(views[name]):
            if label != 8:
                audit["rejected"].append([name, i, "class"])
            elif x == r or y == b:
                audit["rejected"].append([name, i, "degenerate"])
            else:
                valid[name].append(i)

    # Build each graph before blocking against the base. A blocked row must
    # still prevent a many-to-one edge from looking unambiguous.
    partners = {k: _partners(small, views[k], valid["small"], valid[k]) for k in required}
    pool = []
    for name in allowed:
        for i in valid[name]:
            if required:
                support = {k: partners[k].get(i) for k in required}
                audit["support"].append(dict(small=i, **support))
                if None in support.values():
                    audit["rejected"].append([name, i, "not_unique_or_absent"])
                    continue
            pool.append((name, i))

    occupied = base[base[:, 5] == 8]
    extra = []
    for name, i in sorted(pool, key=lambda p: -float(views[p[0]][p[1], 4])):
        box = views[name][i]
        if any(_touches(box, old) for old in occupied):
            audit["rejected"].append([name, i, "base_contact"])
        elif any(_touches(box, old) for old in extra):
            audit["rejected"].append([name, i, "new_contact"])
        elif len(origins) >= 100:
            audit["rejected"].append([name, i, "capacity"])
        else:
            extra.append(box)
            origins.append([name, i])

    merged = np.concatenate((base, np.asarray(extra, np.float32).reshape(-1, 6)))
    order = np.argsort(-merged[:, 4], kind="stable")
    audit["origins"] = [origins[i] for i in order]
    return merged[order], audit
