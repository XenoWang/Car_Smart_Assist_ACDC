"""Frozen, target-local evidence. Boxes and anchor centers use native coordinates."""

import numpy as np

from _detection_attrition import _index, _iou

LEVELS = (8, 16, 32)
WEAK = np.float32(0.01)


def _peak(mask, values):
    """Return the first global anchor index in a tie. Empty evidence stays missing."""
    ids = np.flatnonzero(mask)
    return int(ids[values[ids].argmax()]) if ids.size else None


def _output_evidence(targets, boxes, winners, scores, cuts, final, owners):
    """A final cross-class box may belong to another instance, including a non-focus GT."""
    if (len(final) != len(owners) or len(set(final)) != len(final)
            or any(not _index(i) or not 0 <= i < len(boxes) for i in final)):
        raise ValueError("Invalid final anchors")
    available = set(range(len(targets)))
    wrong = {t["raw_id"]: [] for t in targets if t["class_id"] in (3, 6)}
    gt = np.asarray([t["box"] for t in targets], dtype=np.float64).reshape(-1, 4)
    last = 1.0
    for i, owner in zip(final, owners, strict=True):
        winner = int(winners[i])
        confidence = scores[i, winner]
        if not cuts[winner] <= confidence <= last:
            raise ValueError("Out-of-order or below-threshold output")
        last = confidence
        hits = np.flatnonzero(_iou(boxes[i], gt) >= 0.5).tolist()
        own_class = [k for k in hits if targets[k]["class_id"] == winner]
        choices = [k for k in own_class if k in available]
        if owner is not None:
            if not _index(owner) or owner not in choices:
                raise ValueError("Invalid final owner")
            available.remove(owner)
        elif choices:
            raise ValueError("Unclaimed final match")
        for k in hits:
            if k not in wrong or k in own_class:
                continue
            if owner is not None:
                reason = "matched_elsewhere"
            elif own_class:
                reason = "has_own_class"
            elif len(hits) != 1:
                reason = "ambiguous"
            elif any(p["reason"] is None for p in wrong[k]):
                reason = "duplicate"
            else:
                reason = None
            wrong[k].append(dict(anchor=int(i), winner=winner, hits=hits, reason=reason,
                                 owner=int(owner) if owner is not None else None))
    return wrong


def diagnose(*, targets, boxes, scores, xy, strides, thresholds, final, owners):
    """Compare qualified geometry with unique local peaks, retaining overlapping flags.

    Decisions use unmodified FP32 scores and cutoffs. Diagnostic radii are applied
    to IoU of the native, clipped predicted rectangles, not to the grid points.
    Distances use the grid points divided by the GT's width and height.
    """
    boxes, xy = np.asarray(boxes, dtype=np.float64), np.asarray(xy, dtype=np.float64)
    scores, strides = np.asarray(scores), np.asarray(strides)
    cuts = np.asarray(thresholds, dtype=np.float32)
    n = len(boxes)
    if (boxes.shape != (n, 4) or xy.shape != (n, 2) or scores.shape != (n, 9)
            or strides.shape != (n,) or cuts.shape != (9,) or scores.dtype != np.float32):
        raise ValueError("Misaligned anchors, scores or cuts")
    if (not all(np.isfinite(a).all() for a in (boxes, xy, scores, cuts))
            or (boxes[:, :2] > boxes[:, 2:]).any() or not np.isin(strides, LEVELS).all()
            or ((scores < 0) | (scores > 1)).any() or ((cuts <= 0) | (cuts > 1)).any()):
        raise ValueError("Invalid frame data")
    for k, target in enumerate(targets):
        b = np.asarray(target["box"], dtype=np.float64)
        if (not _index(target["raw_id"]) or target["raw_id"] != k
                or not _index(target["class_id"]) or target["class_id"] not in range(8)
                or b.shape != (4,) or not np.isfinite(b).all() or (b[:2] >= b[2:]).any()):
            raise ValueError("Invalid target")
    winners = scores.argmax(axis=1)
    maximum = scores.max(axis=1)
    wrong = _output_evidence(targets, boxes, winners, scores, cuts, final, owners)
    overlaps = {i: _iou(np.asarray(targets[i]["box"], dtype=np.float64), boxes) for i in wrong}
    result = {}
    for k, iou in overlaps.items():
        c = targets[k]["class_id"]
        box = np.asarray(targets[k]["box"], dtype=np.float64)
        size = box[2:] - box[:2]
        prob = scores[:, c]
        other = np.zeros(n)
        for j, neighbor in overlaps.items():
            if k != j and targets[j]["class_id"] == c:
                np.maximum(other, neighbor, out=other)
        geometry = iou >= 0.5
        qualified = np.flatnonzero(geometry)
        best = int(iou.argmax()) if n else None
        geom_max = float(maximum[qualified].max()) if qualified.size else None
        geom_true = float(prob[qualified].max()) if qualified.size else None
        true_pass = prob >= cuts[c]
        qualified_pass = bool(true_pass[qualified].any())

        def witness(i):
            if i is None:
                return None
            # A nearby grid site need not generate a high-IoU box, or vice versa.
            d = np.linalg.norm((xy[qualified] - xy[i]) / size, axis=1)
            return dict(
                anchor=int(i), stride=int(strides[i]), xy=xy[i].tolist(), box=boxes[i].tolist(),
                iou=float(iou[i]), score=float(prob[i]), winner=int(winners[i]),
                max_score=float(maximum[i]),
                distance_best=float(np.linalg.norm((xy[i] - xy[best]) / size)),
                distance_geometry=float(d.min()) if d.size else None,
                nearest_geometry=int(qualified[d.argmin()]) if d.size else None,
            )

        sensitivity = {}
        for radius in (0.1, 0.3, 0.4):
            region = iou >= radius
            local = region & (iou > other)
            peak = _peak(local, prob)
            passing = local & ~geometry & true_pass & (winners == c)
            shifted = _peak(passing, prob) if not qualified_pass else None
            eligible = bool(qualified.size and peak is not None)
            weak = eligible and geom_max < float(WEAK) and bool(prob[peak] < WEAK)
            local_max = float(maximum[local].max()) if peak is not None else None
            sensitivity[str(radius)] = dict(
                eligible=eligible, local_count=int(local.sum()), local_max=local_max,
                excluded_same=int((region & ~local).sum()),
                tied_same=int((region & (iou == other)).sum()),
                weak=weak, strict_weak=weak and local_max < float(WEAK),
                shift=shifted is not None, peak=witness(peak), shift_witness=witness(shifted),
            )

        levels, level_peaks = {}, {}
        primary_region = (iou >= 0.3) & (iou > other)
        distances = np.linalg.norm(xy - (box[:2] + size / 2), axis=1)
        for stride in LEVELS:
            mask = strides == stride
            anchor = _peak(mask & primary_region, prob)
            levels[str(stride)] = dict(best=_peak(mask, iou), center=_peak(mask, -distances),
                                       local=anchor)
            level_peaks[str(stride)] = witness(anchor)
        main = sensitivity["0.3"]
        confusion = next((p["anchor"] for p in wrong[k] if p["reason"] is None), None)
        result[int(k)] = dict(
            weak=main["weak"], strict_weak=main["strict_weak"], shift=main["shift"],
            confusion=confusion is not None, confusion_witness=witness(confusion),
            loose_confusion=bool(wrong[k]), wrong_final=wrong[k],
            geometry_count=int(qualified.size), geometry_true=geom_true, geometry_max=geom_max,
            geometry_pass=qualified_pass, best=witness(best), levels=levels,
            level_peaks=level_peaks, sensitivity=sensitivity,
        )
    return result
