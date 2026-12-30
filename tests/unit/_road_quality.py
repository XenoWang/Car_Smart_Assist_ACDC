"""Isolated geometry-only ranking of representatives at fixed E output slots."""

from math import isfinite
from numbers import Real

import numpy as np

from _road_views import _iou, fuse, window


ARMS = tuple("ESRD")


def _costs(arm, boxes, quality):
    if arm == "S":
        return -boxes[:, 4]
    if not isinstance(quality, list) or len(quality) != len(boxes):
        raise ValueError("Quality rows must align with the original detections")
    fields = ("pitch",) if arm == "R" else ("pitch", "spread")
    for row in quality:
        for field in fields:
            value = row.get(field) if isinstance(row, dict) else None
            if (not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value)
                    or value < 0 or (field == "pitch" and value == 0)):
                raise ValueError(f"Invalid native {field}")
    # Both metrics are already expressed in original-image pixels.
    return [row[fields[-1]] for row in quality]


def rank(arm, w, h, base, local, qbase=None, qlocal=None):
    """Keep original scores, classes and row identities, even on a geometry swap."""
    if arm not in ARMS:
        raise ValueError("Unknown ranking arm")
    boxes, audit = fuse("E", w, h, base=base, local=local)
    audit["pairs"] = []
    if arm == "E":
        return boxes, audit
    full_cost = _costs(arm, base, qbase)
    local_cost = _costs(arm, local, qlocal)
    # Every valid local obstacle with a >.5 same-class edge was rejected by E.
    # Its strongest recorded match alone does not establish uniqueness.
    ids = [j for _, j, _ in audit["duplicates"]]
    if not ids:
        return boxes, audit
    x, y, _, _ = window(w, h)
    alternatives = local[ids].copy()
    alternatives[:, :4] += np.array([x, y, x, y], np.float32)
    overlap = _iou(boxes, alternatives)
    edges = overlap > .5
    # Each column has at least one base obstacle edge by construction. Count
    # other retained rows of ANY class as conflicts, including local additions.
    unique = edges & (edges.sum(0) == 1) & (edges.sum(1)[:, None] == 1)
    slots, columns = np.nonzero(unique)
    # Keep both original slots if two alternative geometries conflict.
    peers = _iou(alternatives[columns], alternatives[columns]) > .5
    np.fill_diagonal(peers, False)
    for slot, col, conflict in zip(slots.tolist(), columns.tolist(), peers.any(1), strict=True):
        if conflict:
            continue
        source, i = audit["origins"][slot]
        assert source == "base" and boxes[slot, 5] == alternatives[col, 5] == 8
        j = ids[col]
        swap = local_cost[j] < full_cost[i]
        if swap:
            boxes[slot, :4] = alternatives[col, :4]
        audit["pairs"].append(dict(slot=slot, base=i, local=j, chosen="local" if swap else "base",
                                   iou=float(overlap[slot, col])))
    return boxes, audit
