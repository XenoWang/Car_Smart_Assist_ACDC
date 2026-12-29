"""Frozen single-image comparisons after locked, per-view postprocessing."""

from numbers import Integral

import numpy as np


ARMS = tuple("ABCDEF")


def window(width, height):
    """Round the two endpoints independently. Return a half-open pixel crop."""
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0 for n in (width, height)):
        raise ValueError("Expected positive integer image dimensions")
    w, h = int(width), int(height)
    return (w + 2) // 5, (h + 2) // 5, (4 * w + 2) // 5, (4 * h + 2) // 5


def _validate(boxes, width, height):
    if (not isinstance(boxes, np.ndarray) or boxes.dtype != np.float32
            or boxes.ndim != 2 or boxes.shape[1] != 6 or len(boxes) > 100):
        raise ValueError("Expected one postprocessed FP32 view of at most 100 rows")
    if not np.isfinite(boxes).all():
        raise ValueError("Nonfinite detection")
    # Clipping in the original detector can collapse an otherwise valid box.
    if ((boxes[:, :2] < 0).any() or (boxes[:, 2:4] > (width, height)).any()
            or (boxes[:, :2] > boxes[:, 2:4]).any()):
        raise ValueError("Invalid view coordinates")
    score, label = boxes[:, 4], boxes[:, 5]
    if ((score < 0).any() or (score > 1).any() or (label < 0).any() or (label > 8).any()
            or (label != np.floor(label)).any()):
        raise ValueError("Invalid confidence or class")


def _iou(left, right):
    """Cross-view overlaps in original pixels, with zero for empty unions."""
    x = left[:, None, :4].astype(np.float64)
    y = right[None, :, :4].astype(np.float64)
    lo = np.maximum(x[..., :2], y[..., :2])
    hi = np.minimum(x[..., 2:], y[..., 2:])
    intersection = np.maximum(0, hi - lo).prod(axis=2)
    union = (x[..., 2:] - x[..., :2]).prod(axis=2) + (y[..., 2:] - y[..., :2]).prod(axis=2) - intersection
    return np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)


def fuse(arm, width, height, base=None, large=None, local=None):
    """Return native detections and input row identities, without any label data.

    Duplicate entries give the strongest same-class full-frame overlap per
    rejected local box. Conflicts record all retained different-class pairs.
    Both use the original indices of the base and secondary views, in order.
    """
    if arm not in ARMS:
        raise ValueError("Unknown comparison arm")
    left, top, right, bottom = window(width, height)
    audit = {k: [] for k in ("origins", "filtered", "edge", "degenerate", "duplicates", "capped", "conflicts")}
    if arm in ("A", "B"):
        name, single = ("base", base) if arm == "A" else ("large", large)
        _validate(single, width, height)
        audit["origins"] = [[name, i] for i in range(len(single))]
        return single.copy(), audit

    _validate(base, width, height)
    if arm == "C":
        _validate(large, width, height)
        source, secondary = "large", large
        primary_ids = np.flatnonzero(base[:, 5] != 8)
        extra_ids = np.flatnonzero(large[:, 5] == 8)
        audit["filtered"].extend(["base", i] for i in np.flatnonzero(base[:, 5] == 8).tolist())
        audit["filtered"].extend(["large", i] for i in np.flatnonzero(large[:, 5] != 8).tolist())
    else:
        w, h = right - left, bottom - top
        _validate(local, w, h)
        source, secondary = "local", local.copy()
        secondary[:, :4] += np.array([left, top, left, top], np.float32)
        primary_ids = np.arange(len(base))
        extra_ids = []
        for i, (x1, y1, x2, y2, _, label) in enumerate(secondary.tolist()):
            if x1 >= x2 or y1 >= y2:
                audit["degenerate"].append([source, i])
            elif x1 <= left or y1 <= top or x2 >= right or y2 >= bottom:
                audit["edge"].append([source, i])
            elif arm == "E" and label != 8:
                audit["filtered"].append([source, i])
            elif arm == "F" and (label == 8 or (x2 - x1) * (y2 - y1) * 960**2 >= 1024 * max(width, height)**2):
                audit["filtered"].append([source, i])
            else:
                extra_ids.append(i)
        extra_ids = np.asarray(extra_ids, dtype=np.intp)

    primary = base[primary_ids]
    extra = secondary[extra_ids]
    overlap = _iou(primary, extra)
    same = primary[:, None, 5] == extra[None, :, 5]
    duplicate = np.where(same, overlap, 0)
    drop = (duplicate > .5).any(axis=0)
    for j in np.flatnonzero(drop):
        i = int(duplicate[:, j].argmax())
        audit["duplicates"].append([int(primary_ids[i]), int(extra_ids[j]), float(overlap[i, j])])

    # Reserve full-view slots first. A higher scoring new box cannot evict one.
    order = np.argsort(-extra[:, 4], kind="stable")
    order = order[~drop[order]]
    capacity = 100 - len(primary)
    keep = order[:capacity]
    audit["capped"] = [[source, i] for i in extra_ids[order[capacity:]].tolist()]
    for i, col in np.argwhere((~same[:, keep]) & (overlap[:, keep] > .5)):
        j = keep[col]
        audit["conflicts"].append([int(primary_ids[i]), int(extra_ids[j]), float(overlap[i, j])])

    merged = np.concatenate((primary, extra[keep]))
    origins = [["base", i] for i in primary_ids.tolist()] + [[source, i] for i in extra_ids[keep].tolist()]
    rank = np.argsort(-merged[:, 4], kind="stable")
    audit["origins"] = [origins[i] for i in rank]
    return merged[rank], audit
