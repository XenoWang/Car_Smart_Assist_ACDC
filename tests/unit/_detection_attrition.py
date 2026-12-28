"""Identify the first empty set of eligible proposals, without changing inference."""

from itertools import pairwise

import numpy as np

CHAIN = ("geometry", "best_class", "threshold", "max_nms", "nms", "max_det", "one_to_one")
STAGES = (*CHAIN, "matched")


def _iou(box, boxes):
    """Preserve the input precision, including the class offsets in NMS."""
    extent = np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])
    cross = np.maximum(extent, 0).prod(axis=1)
    area = np.prod(box[2:] - box[:2]) + (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    union = area - cross
    return np.divide(cross, union, out=np.zeros_like(cross), where=union > 0)


def _index(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _validate_steps(steps, boxes, winners, scores, cuts, max_nms, max_det, nms_iou):
    if set(steps) != set(CHAIN[2:6]):
        raise ValueError("Wrong stage names")
    ids = {k: np.asarray(steps[k]) for k in CHAIN[2:6]}
    for indices in ids.values():
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or (indices < 0).any()
                or (indices >= len(boxes)).any() or len(np.unique(indices)) != len(indices)):
            raise ValueError("Invalid or duplicate proposal index")
    for first, second in pairwise(ids.values()):
        if not np.isin(second, first).all():
            raise ValueError("Non-nested proposal sets")
    confidence = scores[np.arange(len(boxes)), winners]
    passed = np.flatnonzero(confidence >= cuts[winners])
    if not np.array_equal(ids["threshold"], passed):
        raise ValueError("Incorrect original-class threshold")
    pool, kept = ids["max_nms"], ids["nms"]
    if len(pool) != min(len(passed), max_nms):
        raise ValueError("Wrong pre-NMS budget")
    if len(pool) < len(passed):
        # Rank ties may have different order on different devices.
        if not np.array_equal(confidence[pool], np.sort(confidence[passed])[::-1][:max_nms]):
            raise ValueError("Wrong pre-NMS rank")
    elif not np.array_equal(pool, passed):
        raise ValueError("Changed pre-NMS order")
    if (confidence[kept[1:]] > confidence[kept[:-1]]).any():
        raise ValueError("NMS kept scores out of order")
    if not np.array_equal(kept[:max_det], ids["max_det"]):
        raise ValueError("Incorrect output cap")

    # Check against untrimmed canvas boxes, exactly the locked FP32 offset convention.
    shifted = boxes + winners[:, None].astype(np.float32) * np.float32(7680)
    suppressed = {}
    for i in kept:
        same = pool[(winners[pool] == winners[i]) & (pool != i)]
        overlap = _iou(shifted[i], shifted[same])
        for j, value in zip(same[overlap > nms_iou], overlap[overlap > nms_iou], strict=True):
            if confidence[i] >= confidence[j]:
                suppressed.setdefault(int(j), dict(
                    anchor=int(j), by=int(i), iou=float(value),
                    tied_score=bool(confidence[i] == confidence[j]),
                ))
    if set(suppressed) != set(pool) - set(kept):
        raise ValueError("Missing or inconsistent same-class NMS witness")
    return ids, suppressed


def _owners(targets, native, winners, final, matches):
    # The saved final order is already descending with a stable tie order.
    # Check each owner against all remaining same-class boxes, not just the two classes of interest.
    if any(not _index(k) or not _index(v) for k, v in matches.items()):
        raise ValueError("Invalid match index")
    labels = np.asarray([t["class_id"] for t in targets])
    gt = np.asarray([t["box"] for t in targets], dtype=np.float64).reshape(-1, 4)
    available = np.ones(len(gt), dtype=bool)
    assignment = {}
    for det, i in enumerate(final):
        eligible = np.flatnonzero(available & (labels == winners[i]))
        if len(eligible):
            overlap = _iou(native[i], gt[eligible])
            best = overlap.argmax()
            if overlap[best] >= 0.5:
                owner = int(eligible[best])
                assignment[owner] = det
                available[owner] = False
    if assignment != matches:
        raise ValueError("Invalid one-to-one ownership")
    return {det: rid for rid, det in assignment.items()}


def _stride(i):
    return 8 if i < 144**2 else 16 if i < 144**2 + 72**2 else 32


def analyze_frame(*, targets, boxes, scores, steps, thresholds, width, height, gain, pad,
                  matches, max_nms=30000, max_det=100, nms_iou=0.5):
    """Inspect a frame's real locked path. Every stage uses the same final-scoring geometry.

    For witness ties select the lowest raw index. NMS attribution identifies an
    eligible kept suppressor, not a device-specific execution order among tied scores.
    """
    boxes, scores = np.asarray(boxes), np.asarray(scores)
    cuts = np.asarray(thresholds, dtype=np.float32)
    offset = np.asarray(pad, dtype=np.float64)
    if (boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes), 9)
            or cuts.shape != (9,) or boxes.dtype != np.float32 or scores.dtype != np.float32):
        raise ValueError("Expected FP32 boxes and nine classification scores")
    if (not all(np.isfinite(a).all() for a in (boxes, scores, cuts, offset, [width, height, gain]))
            or not 0 <= nms_iou <= 1 or any(not _index(k) or k <= 0 for k in (max_det, max_nms))
            or min(width, height, gain) <= 0 or offset.shape != (2,)
            or (boxes[:, :2] > boxes[:, 2:]).any()
            or ((scores < 0) | (scores > 1)).any() or ((cuts <= 0) | (cuts > 1)).any()):
        raise ValueError("Invalid frame data")
    for rid, t in enumerate(targets):
        x, y, r, b = t["box"]
        if (not _index(t["raw_id"]) or t["raw_id"] != rid
                or not _index(t["class_id"]) or t["class_id"] not in range(8)
                or not (0 <= x < r <= width and 0 <= y < b <= height)):
            raise ValueError("Invalid target or raw identity")
    winners = scores.argmax(axis=1)
    ids, suppressed = _validate_steps(
        steps, boxes, winners, scores, cuts, max_nms, max_det, nms_iou
    )
    offset = np.tile(offset, 2)
    native = np.clip((boxes.astype(np.float64) - offset) / gain, 0, [width, height] * 2)
    final = ids["max_det"]
    owners = _owners(targets, native, winners, final, matches)
    result = []
    for t in targets:
        c, rid = int(t["class_id"]), int(t["raw_id"])
        if c not in (3, 6):
            continue
        gt = np.asarray(t["box"], dtype=np.float64)
        raw_iou = _iou(gt * gain + offset, boxes.astype(np.float64))
        iou = _iou(gt, native)
        raw_ok, ok = raw_iou >= 0.5, iou >= 0.5
        correct = ok & (winners == c)
        geom = np.flatnonzero(ok)
        top = np.flatnonzero(correct)
        survivors = dict(geometry=geom.tolist(), best_class=top.tolist())
        for key, subset in ids.items():
            survivors[key] = subset[correct[subset]].tolist()
        matched = int(final[matches[rid]]) if rid in matches else None
        survivors["one_to_one"] = [] if matched is None else [matched]
        counts = {k: len(v) for k, v in survivors.items()}
        stage = next((k for k in CHAIN if not counts[k]), "matched")
        competing = [
            dict(anchor=int(final[d]), detection=int(d), raw_id=owners.get(d))
            for d in np.flatnonzero(correct[final])
        ]
        if stage == "one_to_one" and any(p["raw_id"] is None for p in competing):
            raise ValueError("Unclaimed eligible final detection")

        def witness(i):
            if i is None:
                return None
            p = scores[i].astype(np.float64)
            others = p.copy()
            others[c] = -1
            rival = int(others.argmax())
            return dict(
                anchor=int(i), stride=_stride(i), box=native[i].tolist(), canvas=boxes[i].tolist(),
                iou=float(iou[i]), raw_iou=float(raw_iou[i]), scores=p.tolist(),
                winner=int(winners[i]), true_score=float(p[c]), rival=rival,
                rival_score=float(p[rival]), margin=float(p[c] - p[rival]),
                threshold=float(cuts[c]), gap=float(p[c] - cuts[c]),
            )

        wrong = np.sort(final[ok[final] & (winners[final] != c)])
        passed_true = scores[:, c] >= cuts[c]
        per_level = {}
        for s, start, end in ((8, 0, 20736), (16, 20736, 25920), (32, 25920, 27216)):
            part = iou[start:end]
            per_level[str(s)] = float(part.max()) if len(part) else None
        result.append(dict(
            raw_id=rid, class_id=c, stage=stage, counts=counts, survivors=survivors,
            matched_anchor=matched, owners=competing,
            suppressions=[suppressed[i] for i in survivors["max_nms"] if i in suppressed],
            best_iou=witness(iou.argmax() if len(iou) else None),
            best_true=witness(geom[scores[geom, c].argmax()] if len(geom) else None),
            best_winner=witness(top[scores[top, c].argmax()] if len(top) else None),
            global_true=witness(scores[:, c].argmax() if len(scores) else None),
            wrong_final=witness(wrong[iou[wrong].argmax()] if len(wrong) else None),
            level_iou=per_level, unclipped_count=int(raw_ok.sum()),
            clip_gained=int((ok & ~raw_ok).sum()), clip_lost=int((raw_ok & ~ok).sum()),
            wrong_winner=int((ok & (winners != c)).sum()),
            lost_class_above_threshold=int((ok & (winners != c) & passed_true).sum()),
            below_threshold=int((ok & ~passed_true).sum()),
        ))
    return result
