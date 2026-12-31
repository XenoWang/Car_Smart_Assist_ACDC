"""Inference-visible support for frozen native obstacle boxes, before score filtering."""

from dataclasses import dataclass
from math import fsum
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class _Pool:
    bounds: tuple | None
    anchors: np.ndarray
    boxes: np.ndarray
    area: np.ndarray
    scores: np.ndarray


def _rectangle(values):
    box = np.asarray(values, dtype=np.float64)
    if (box.shape != (4,) or not np.isfinite(box).all() or (box[:2] < 0).any()
            or (box[:2] >= box[2:]).any()):
        raise ValueError("Expected a finite positive-area native rectangle")
    return tuple(box.tolist())


def prepare(raw, native, bounds):
    """Snapshot obstacle winners in original anchor order. None means a full image."""
    if (not isinstance(raw, np.ndarray) or raw.ndim != 2 or raw.shape[0] != 13
            or raw.dtype != np.float32 or not np.isfinite(raw).all()
            or (raw[4:] < 0).any() or (raw[4:] > 1).any()):
        raise ValueError("Expected a finite FP32 head with nine probabilities")
    if (not isinstance(native, np.ndarray) or native.shape != (raw.shape[1], 4)
            or native.dtype not in (np.float32, np.float64) or not np.isfinite(native).all()
            or (native[:, :2] < 0).any() or (native[:, :2] > native[:, 2:]).any()):
        raise ValueError("Expected aligned, clipped native boxes")
    valid = (raw[4:].argmax(axis=0) == 8) & (native[:, :2] < native[:, 2:]).all(axis=1)
    if bounds is not None:
        bounds = _rectangle(bounds)
        valid &= (native[:, :2] > bounds[:2]).all(axis=1) & (native[:, 2:] < bounds[2:]).all(axis=1)
    ids = np.flatnonzero(valid)
    boxes = native[ids].astype(np.float64, copy=False)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    return _Pool(bounds, ids, boxes, area, raw[12, ids])


def _one(box, pool):
    x, y, r, b = box
    if pool.bounds is not None:
        l, t, right, bottom = pool.bounds
        if not (l < x and t < y and r < right and b < bottom):
            return dict(status="outside", anchor=None, score=None, iou=None)
    left, top, right, bottom = pool.boxes.T
    ids = np.flatnonzero((left < r) & (top < b) & (right > x) & (bottom > y))
    widths = np.minimum(right[ids], r) - np.maximum(left[ids], x)
    heights = np.minimum(bottom[ids], b) - np.maximum(top[ids], y)
    inter = widths * heights
    iou = inter / (pool.area[ids] + (r - x) * (b - y) - inter)
    accepted = np.flatnonzero(iou >= .5)
    if not len(accepted):
        return dict(status="missing", anchor=None, score=0., iou=None)
    # argmax keeps the first occurrence, including when the runner-up has higher IoU.
    best = accepted[pool.scores[ids[accepted]].argmax()]
    index = ids[best]
    return dict(status="match", anchor=int(pool.anchors[index]),
                score=float(pool.scores[index]), iou=float(iou[best]))


def evidence(box, origin, pools, cutoff):
    """One maximum per other view. Crop-edge queries are unobservable, not negative votes."""
    box = _rectangle(box)
    if origin not in pools:
        raise ValueError("Unknown origin view")
    if not isinstance(cutoff, Real) or isinstance(cutoff, bool) or not 0 < cutoff <= 1:
        raise ValueError("Invalid obstacle cutoff")
    views = {name: _one(box, p) for name, p in pools.items() if name != origin}
    scores = [r["score"] for r in views.values() if r["status"] != "outside"]
    # The locked per-class thresholds are applied in the head's FP32 precision.
    threshold = float(np.float32(cutoff))
    votes = sum(r["status"] == "match" and r["score"] >= threshold for r in views.values())
    return dict(mean=fsum(scores) / len(scores) if scores else 0., votes=votes,
                available=len(scores), views=views)
