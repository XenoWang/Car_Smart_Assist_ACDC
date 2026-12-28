"""Geometry-locked layer probes and per-target photometry on native RGB pixels."""

import numpy as np


def _rect(box):
    edges = np.asarray(box, dtype=np.float64)
    if edges.shape != (4,) or not np.isfinite(edges).all() or (edges[:2] >= edges[2:]).any():
        raise ValueError("Invalid target rectangle")
    return edges


def nearest(box, xy):
    """Use the archived center definition including the first row-major tie."""
    b = _rect(box)
    points = np.asarray(xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Invalid grid")
    d = np.linalg.norm(points - (b[:2] + (b[2:] - b[:2]) / 2), axis=1)
    return int(d.argmin())


def photometry(rgb, box):
    """BT.601 luma on encoded RGB. Include intersected pixels once, exclude padding."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected native uint8 RGB")
    b = _rect(box)
    limit = np.array(rgb.shape[:2][::-1])
    x, y = np.clip(np.floor(b[:2]), 0, limit).astype(int)
    r, bottom = np.clip(np.ceil(b[2:]), 0, limit).astype(int)
    if x >= r or y >= bottom:
        raise ValueError("No visible pixels")
    patch = rgb[y:bottom, x:r].astype(np.float64)
    luma = patch @ np.array([0.299, 0.587, 0.114])
    lo, hi = np.percentile(luma, [10, 90])
    return dict(mean=float(luma.mean()), std=float(luma.std()), pixels=int(luma.size),
                p10=float(lo), p90=float(hi), range80=float(hi - lo))


def channel_effect(vectors, weights, bias, logits, category):
    """True-class evidence and true-minus-strongest-rival evidence, bias separate."""
    f, w, b, z = [np.asarray(x, dtype=np.float64) for x in (vectors, weights, bias, logits)]
    if (f.ndim != 2 or not f.size or w.shape != (9, f.shape[1]) or b.shape != (9,)
            or z.shape != (len(f), 9) or category not in (3, 6)):
        raise ValueError("Wrong feature or class shape")
    if not all(np.isfinite(x).all() for x in (f, w, b, z)):
        raise ValueError("Nonfinite classifier data")
    # Compare every channel, including all possible rivals, with measured logits.
    bound = np.finfo(np.float32).eps * (w.shape[1] + 2) * (abs(f) @ abs(w.T) + abs(b) + 1)
    if (abs(f @ w.T + b - z) > bound).any():
        raise ValueError("Readout mismatch")
    opponent = np.argmax(np.where(np.arange(9) == category, -np.inf, z), axis=1)
    truth = f * w[category]
    margin = f * (w[category] - w[opponent])
    return truth, margin, b[category] - b[opponent], opponent
