"""Read-only candidate geometry for the five frozen road-obstacle comparisons."""

from numbers import Integral

import numpy as np


ARMS = tuple("EWHJK")


def _check(rows):
    if (not isinstance(rows, np.ndarray) or rows.dtype != np.float32
            or rows.ndim != 2 or rows.shape[1] != 6 or not np.isfinite(rows).all()):
        raise ValueError("Expected finite FP32 rows with six fields")
    if ((rows[:, :2] < 0).any() or (rows[:, 2:4] < rows[:, :2]).any()
            or (rows[:, 4:] < 0).any() or (rows[:, 4] > 1).any()
            or (rows[:, 5] != np.floor(rows[:, 5])).any()):
        raise ValueError("Invalid coordinates, score or index")


def _pool(rows):
    _check(rows)
    if len(np.unique(rows[:, 5])) != len(rows):
        raise ValueError("Repeated raw anchor in a view")
    # A box clipped to zero width or height cannot corroborate another view.
    return rows[(rows[:, 2:4] > rows[:, :2]).all(axis=1)].astype(np.float64)


def _overlap(box, rows):
    wh = box[2:4] - box[:2]
    sizes = rows[:, 2:4] - rows[:, :2]
    lo = np.maximum(box[:2], rows[:, :2])
    hi = np.minimum(box[2:4], rows[:, 2:4])
    intersection = np.maximum(hi - lo, 0).prod(axis=1)
    union = wh.prod() + sizes.prod(axis=1) - intersection
    fraction = np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)
    return fraction, intersection, sizes


def _best(rows, mask, factor=1.0):
    subset = rows[mask]
    if not len(subset):
        return None
    # Select the smaller original anchor even if the raw rows were permuted.
    scores = subset[:, 4] * factor
    ties = subset[scores == scores.max()]
    return ties[ties[:, 5].argmin()]


def _pair(arm, seed, full, local):
    iou, intersection, sizes = _overlap(seed, full)
    if arm == "W":
        return _best(full, iou >= .5), None
    wh = seed[2:4] - seed[:2]
    valid = ((intersection >= .5 * wh.prod()) & (sizes <= 4 * wh).all(axis=1)
             & (np.abs(full[:, 3] - seed[3]) <= .5 * wh[1]))
    if arm == "H":
        return _best(full, valid), None

    larger = valid & (sizes >= wh).all(axis=1) & (sizes.prod(axis=1) >= 2 * wh.prod())
    best_key, pair = None, (None, None)
    # Restrict by the seed first. Never allocate a full head-by-head matrix.
    for candidate in full[larger]:
        matches = _overlap(candidate, local)[0] >= .5
        partner = _best(local, matches, candidate[4])
        if partner is not None:
            key = (candidate[4] * partner[4], -candidate[5], -partner[5])
            if best_key is None or key > best_key:
                best_key, pair = key, (candidate, partner)
    return pair


def _ref(row):
    if row is None:
        return None
    return dict(anchor=int(row[5]), box=row[:4].tolist(), score=float(row[4]))


def joint(arm, boxes, origins, full, local):
    """Use only accepted E rows as seeds. Pools contain original obstacle winners.

    All inputs are in native pixels. Column 5 is the category for E and the
    original head position for a pool. Audit indices refer to E before removal.
    """
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    _check(boxes)
    if len(boxes) > 100 or (boxes[:, 5] > 8).any() or len(origins) != len(boxes):
        raise ValueError("Invalid E outputs")
    base, extra, sources = [], [], []
    for i, item in enumerate(origins):
        if (not isinstance(item, (list, tuple)) or len(item) != 2 or item[0] not in ("base", "local")
                or not isinstance(item[1], Integral) or isinstance(item[1], bool) or item[1] < 0):
            raise ValueError("Invalid E provenance")
        sources.append([item[0], int(item[1])])
        if item[0] == "local":
            if (boxes[i, 5] != 8 or boxes[i, 4] <= 0 or (boxes[i, 2:4] <= boxes[i, :2]).any()):
                raise ValueError("Expected an accepted local obstacle")
            extra.append(i)
        elif boxes[i, 5] == 8:
            base.append(i)
    if len(set(map(tuple, sources))) != len(sources):
        raise ValueError("Duplicate E origin")

    full, local = _pool(full), _pool(local)
    out = boxes.copy()
    keep = np.ones(len(boxes), dtype=bool)
    changes = {}
    protected = list(base)
    for i in sorted(extra, key=lambda k: -boxes[k, 4]):
        seed = boxes[i].astype(np.float64)
        donor, partner = (None, None) if arm == "E" else _pair(arm, seed, full, local)
        fallback = donor is None and arm != "E"
        support = _pair("W", seed, full, local)[0] if arm == "K" and fallback else None
        status = "original"
        if donor is not None:
            if arm == "W":
                out[i, :4] = (seed[:4] * seed[4] + donor[:4] * donor[4]) / (seed[4] + donor[4])
            else:
                out[i, :2] = np.minimum(seed[:2], donor[:2])
                out[i, 2:4] = np.maximum(seed[2:4], donor[2:4])
            status = "fused"
        elif fallback:
            status = "fallback"
            if arm == "K" and support is None:
                keep[i] = False
                status = "rejected"

        suppressor, fraction = None, None
        if arm != "E" and keep[i] and protected:
            overlaps = _overlap(out[i].astype(np.float64), out[protected].astype(np.float64))[0]
            duplicates = np.flatnonzero(overlaps > .5)
            if len(duplicates):
                k = duplicates[0]
                suppressor, fraction = protected[k], float(overlaps[k])
                keep[i] = False
                status = "duplicate"
        if keep[i]:
            protected.append(i)
        changes[i] = dict(e_index=i, before=seed[:4].tolist(), after=out[i, :4].tolist(),
                          full=_ref(donor), local=_ref(partner), w_support=_ref(support),
                          fallback=fallback, status=status, suppressed_by=suppressor,
                          suppression_iou=fraction)
    indices = np.flatnonzero(keep).tolist()
    audit = dict(origins=[sources[i] for i in indices], kept=indices, changes=[changes[i] for i in extra])
    return out[keep], audit
