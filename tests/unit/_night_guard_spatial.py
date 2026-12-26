"""Frozen classification-output gradients on the 1152-pixel night canvas."""

import numpy as np

STRIDES = (8, 16, 32)


def _index(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def summarize(xy, strides, fg, grad, boxes, points, clip):
    """One class and one actual view. Use the *assigner's* full foreground mask.

    Boxes and positive anchors use original annotation IDs. Rows are independent
    per target, so only the class union is additive over disjoint spatial zones.
    near_down and near_up both include 'both'. 'neither' includes unexposed
    content on levels with no signed positives. Post values are static products
    with the supplied measured window coefficient, not new clipping runs.
    """
    xy = np.asarray(xy, dtype=np.float64)
    strides, fg = np.asarray(strides), np.asarray(fg)
    grad = np.asarray(grad, dtype=np.float64)
    n = grad.size
    if xy.shape != (n, 2) or grad.shape != (n,) or fg.shape != (n,) or strides.shape != (n,):
        raise ValueError("Misaligned anchors")
    if fg.dtype != np.bool_ or not np.isin(strides, STRIDES).all():
        raise ValueError("Expected boolean foreground and known strides")
    if not (np.isfinite(xy).all() and np.isfinite(grad).all() and 0 < clip <= 1):
        raise ValueError("Invalid coordinate, gradient or clipping factor")
    if (grad[~fg] < 0).any():
        raise ValueError("Negative background derivative")
    if boxes.keys() != points.keys() or not all(_index(k) and k >= 0 for k in boxes):
        raise ValueError("Invalid or unmatched raw IDs")

    clip = float(clip)
    x, y = xy.T
    content = ~fg & (y >= 252) & (y < 900)
    levels = {"all": np.ones(n, dtype=bool), **{str(s): strides == s for s in STRIDES}}

    def measure(mask):
        count = int(mask.sum())
        pre = float(np.abs(grad[mask]).sum())
        post = pre * clip
        return dict(
            count=count,
            pre=pre,
            post=post,
            pre_mean=pre / count if count else None,
            post_mean=post / count if count else None,
        )

    def collect(inside, expanded, positive, near_down, near_up):
        regions = dict(
            background=~fg,
            content=content,
            padding=~fg & ~content,
            inside=content & inside,
            ring=content & expanded & ~inside,
            other=content & ~expanded,
            up=positive & (grad < 0),
            down=positive & (grad > 0),
            zero=positive & (grad == 0),
            near_down=near_down,
            near_up=near_up,
            both=near_down & near_up,
            neither=content & ~(near_down | near_up),
        )
        return {
            name: {zone: measure(level & mask) for zone, mask in regions.items()}
            for name, level in levels.items()
        }

    # Compute each union directly on the grid. Nested boxes and overlapping
    # neighborhoods must never duplicate a class/anchor observation.
    union = np.zeros((5, n), dtype=bool)
    targets = {}
    for raw_id, box in boxes.items():
        box = np.asarray(box, dtype=np.float64)
        if box.shape != (4,) or not np.isfinite(box).all() or (box[:2] >= box[2:]).any():
            raise ValueError("Invalid loss box")
        left, top, right, bottom = box
        inside = (x > left) & (y > top) & (x < right) & (y < bottom)
        expanded = (
            (x >= left - strides)
            & (y >= top - strides)
            & (x <= right + strides)
            & (y <= bottom + strides)
        )
        positive, near_down, near_up = np.zeros((3, n), dtype=bool)
        for i in points[raw_id]:
            if not _index(i) or not 0 <= i < n or not fg[i] or not inside[i]:
                raise ValueError("Invalid positive anchor")
            if positive[i] or union[2, i]:
                raise ValueError("Duplicate positive ownership")
            positive[i] = True
            if grad[i] != 0:
                adjacent = content & (strides == strides[i])
                adjacent &= (np.abs(x - x[i]) <= strides[i]) & (np.abs(y - y[i]) <= strides[i])
                if grad[i] > 0:
                    near_down |= adjacent
                else:
                    near_up |= adjacent
        masks = (inside, expanded, positive, near_down, near_up)
        targets[str(raw_id)] = collect(*masks)
        union |= np.stack(masks)

    rows = collect(*union)
    for name, row in rows.items():
        row["targets"] = {k: v[name] for k, v in targets.items()}
    return rows
