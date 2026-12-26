"""Offline audit of one real TAL target on all three feature levels."""

import numpy as np


def _geometry(decoded, box):
    """Independent float64 xyxy decomposition, matching bbox_iou's 1e-7 convention."""
    tiny = 1e-7
    lo, hi = decoded[:, :2], decoded[:, 2:]
    size = hi - lo
    target = box[2:] - box[:2]
    cross = np.minimum(hi, box[2:]) - np.maximum(lo, box[:2])
    inter = np.maximum(cross, 0).prod(axis=1)
    union = np.prod(size, axis=1) + target.prod() - inter + tiny * (1 + size[:, 0] + target[0])
    iou = inter / union

    span = np.maximum(hi, box[2:]) - np.minimum(lo, box[:2])
    diagonal2 = (span ** 2).sum(axis=1) + tiny
    delta = lo + size / 2 - (box[:2] + target / 2)
    center = (delta ** 2).sum(axis=1) / diagonal2
    angle = np.arctan2(size[:, 0], size[:, 1] + tiny) - np.arctan2(target[0], target[1] + tiny)
    v = (2 * angle / np.pi) ** 2
    aspect = v ** 2 / (1 - iou + v + tiny)

    # FP32 center subtraction loses precision for small boxes far from the
    # origin. Scale its allowance by coordinate / enclosing diagonal, separate
    # from the area, angle and division operations (32 FP32 epsilons).
    extent = np.maximum(np.abs(decoded).max(axis=1), np.abs(box).max())
    tolerance = np.finfo(np.float32).eps * (32 + 8 * extent / np.sqrt(diagonal2))
    return iou, center, aspect, iou - center - aspect, tolerance


def _check_shortlist(inside, metric, pre, topk):
    # TAL ranks the entire grid, including zero ties outside the box. It then
    # intersects with the inside mask. Never assume a tie-breaking order.
    cutoff = float(np.partition(metric, -topk)[-topk])
    mandatory = inside & (metric > cutoff)
    possible = inside & (metric >= cutoff)
    hidden = int((~inside & (metric == cutoff)).sum())
    if ((mandatory & ~pre).any() or (pre & ~possible).any()
            or not topk - hidden <= pre.sum() <= topk):
        raise ValueError("Inconsistent cross-level top-k shortlist")
    return cutoff


def trace_target(*, xy, strides, decoded, box, prob, metric, overlap, pre, fg, owned,
                 soft, bce, grad, topk=10, eps=1e-9):
    """Audit the captured shortlist and post-conflict target for a single GT.

    soft, bce and grad are actual class-channel observations. A different
    owner of the same class may supply a nonzero soft score. Only owned
    positions can be checked against this GT's normalization.
    """
    xy, decoded, box, prob, metric, overlap, soft, bce, grad = (
        np.asarray(a, dtype=np.float64)
        for a in (xy, decoded, box, prob, metric, overlap, soft, bce, grad)
    )
    strides, pre, fg, owned = map(np.asarray, (strides, pre, fg, owned))
    n = prob.size
    vectors = (strides, prob, metric, overlap, pre, fg, owned, soft, bce, grad)
    if (xy.shape != (n, 2) or decoded.shape != (n, 4) or box.shape != (4,)
            or any(a.shape != (n,) for a in vectors)):
        raise ValueError("Misaligned assignment arrays")
    if (not isinstance(topk, (int, np.integer)) or isinstance(topk, (bool, np.bool_))
            or not 1 <= topk <= n or not np.isfinite(eps) or eps <= 0):
        raise ValueError("Invalid top-k or epsilon")
    topk, eps = int(topk), float(eps)
    if any(a.dtype != np.bool_ for a in (pre, fg, owned)) or not np.isin(strides, (8, 16, 32)).all():
        raise ValueError("Invalid masks or strides")
    if not all(np.isfinite(a).all() for a in (xy, decoded, box, *vectors)):
        raise ValueError("Non-finite assignment data")
    if (box[:2] >= box[2:]).any() or (decoded[:, :2] > decoded[:, 2:]).any():
        raise ValueError("Invalid xyxy box")
    if any((a < 0).any() or (a > 1).any() for a in (prob, metric, overlap, soft, bce)):
        raise ValueError("Score outside [0, 1]")
    # Multi-GT conflicts use argmax over ALL GT overlaps, not only pre.
    if ((pre | owned) & ~fg).any() or (soft[~fg] != 0).any() or (grad[~fg] < 0).any():
        raise ValueError("Inconsistent foreground")
    if not np.array_equal(soft.astype(np.float16), bce):
        raise ValueError("Incorrect FP16 BCE conversion")

    inside = ((xy - box[:2] > 1e-9) & (box[2:] - xy > 1e-9)).all(axis=1)
    if (overlap[~inside] != 0).any() or (metric[~inside] != 0).any():
        raise ValueError("Unmasked outside data")
    iou, center, aspect, ciou, tolerance = _geometry(decoded, box)
    if (inside & (np.abs(overlap - np.maximum(ciou, 0)) > tolerance)).any():
        raise ValueError("CIoU mismatch")
    # Check the exponent separately using actual q, so localization roundoff
    # cannot obscure a wrong power. Allow FP32 pow, multiply and subnormal noise.
    expected = np.sqrt(prob) * overlap ** 6
    if not np.allclose(metric, expected, rtol=2e-6, atol=2e-45):
        raise ValueError("Alignment mismatch")
    cutoff = _check_shortlist(inside, metric, pre, topk)

    def peak(values):
        if not owned.any():
            return None, []
        maximum = float(values[owned].max())
        return maximum, np.flatnonzero(owned & (values == maximum)).tolist()

    max_q, q_ids = peak(overlap)
    max_metric, m_ids = peak(metric)
    normalized = np.zeros(n)
    if m_ids:
        normalized[owned] = metric[owned] * max_q / (max_metric + eps)
        # The numerator is multiplied in FP32 before division.
        atol = 2e-45 / (max_metric + eps)
        if not np.allclose(soft[owned], normalized[owned], rtol=1e-6, atol=atol):
            raise ValueError("Post-conflict soft score mismatch")

    def reason(i):
        if fg[i]:
            return None
        if not inside[i]:
            return "outside"
        if not overlap[i]:
            return "zero_q"
        if not prob[i]:
            return "zero_p"
        if not metric[i]:
            return "zero_metric"
        return "topk" if metric[i] < cutoff else "tie"

    # Probability ranking here selects observations only, not TAL candidates.
    background = ~fg & (strides == 16) & (xy[:, 1] >= 252) & (xy[:, 1] < 900)
    ids = np.flatnonzero(background)
    first = ids[np.argsort(-prob[ids], kind="stable")[:10]]
    keep = inside | pre | owned | (soft > 0) | (background & (prob >= 0.5))
    keep[first] = True
    ordered = np.sort(metric)
    points = []
    for i in np.flatnonzero(keep).tolist():
        left = np.searchsorted(ordered, metric[i])
        right = np.searchsorted(ordered, metric[i], side="right")
        points.append(dict(
            anchor=i, xy=xy[i].tolist(), stride=int(strides[i]), decoded=decoded[i].tolist(),
            inside=bool(inside[i]), p=float(prob[i]), iou=float(iou[i]),
            center_penalty=float(center[i]), aspect_penalty=float(aspect[i]), ciou=float(ciou[i]),
            q=float(overlap[i]) if inside[i] else None, metric=float(metric[i]),
            higher=int(n - right), tied=int(right - left),
            pre=bool(pre[i]), fg=bool(fg[i]), owned=bool(owned[i]),
            soft=float(soft[i]), bce=float(bce[i]), grad=float(grad[i]), reason=reason(i),
            q_ratio=float(overlap[i] / max_q) if inside[i] and max_q else None,
            metric_ratio=float(metric[i] / max_metric) if inside[i] and max_metric else None,
            soft_expected=float(normalized[i]) if owned[i] else None,
        ))
    return dict(
        box=box.tolist(), topk=topk, cutoff=cutoff, max_q=max_q, max_metric=max_metric,
        max_q_anchors=q_ids, max_metric_anchors=m_ids, points=points,
    )
