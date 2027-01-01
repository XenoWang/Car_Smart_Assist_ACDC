"""Post-hoc, per-GT observation of the six frozen Lost & Found heads."""

from functools import lru_cache
from numbers import Real

import numpy as np


_LEVELS = (8, 16, 32)
_VIEWS = ("base", "local", "small", "flipped", "mirror_full", "mirror_local")


@lru_cache(maxsize=6)
def _grid(view):
    # All six inputs are 2:1 without padding. Preserve the head's original
    # row-major indices even when the native center is reflected.
    width = 960 if view in ("small", "flipped") else 1152
    left, top, span = (410, 205, 1228) if view in ("local", "mirror_local") else (0, 0, 2048)
    blocks = []
    for level, stride in enumerate(_LEVELS):
        y, x = np.indices((width // (2 * stride), width // stride)).reshape(2, -1)
        pitch = span * stride / width
        cx = left + (x + .5) * pitch
        if view in ("flipped", "mirror_full", "mirror_local"):
            cx = 2048 - cx
        blocks.append(np.stack([np.full_like(x, level), y, x, cx, top + (y + .5) * pitch]))
    grid = np.concatenate(blocks, axis=1)
    grid.setflags(write=False)
    return grid


def probe(raw, native, view, box, cut):
    """Observe pre-filter candidates. GT is never a detector or fusion input.

    A neighbor is an off-target obstacle winner with positive box overlap,
    its grid or predicted center in the GT, and each side at most twice the
    corresponding GT side. The size restriction only defines this diagnostic.
    """
    if view not in _VIEWS or not isinstance(cut, Real) or isinstance(cut, bool) or not 0 < cut <= 1:
        raise ValueError("Invalid view or cutoff")
    levels, ys, xs, cx, cy = _grid(view)
    if (not isinstance(raw, np.ndarray) or raw.dtype != np.float32 or raw.shape != (13, len(cx))
            or not np.isfinite(raw).all() or (raw[4:] < 0).any() or (raw[4:] > 1).any()):
        raise ValueError("Invalid frozen head")
    if (not isinstance(native, np.ndarray) or native.shape != (len(cx), 4)
            or native.dtype not in (np.float32, np.float64) or not np.isfinite(native).all()
            or (native[:, :2] < 0).any() or (native[:, 2:] > (2048, 1024)).any()
            or (native[:, :2] > native[:, 2:]).any()):
        raise ValueError("Invalid native boxes")
    gt = np.asarray(box, dtype=np.float64)
    if (gt.shape != (4,) or not np.isfinite(gt).all() or (gt[:2] < 0).any()
            or (gt[2:] > (2048, 1024)).any() or (gt[:2] >= gt[2:]).any()):
        raise ValueError("Invalid annotation")

    def inside(x, y):
        return (gt[0] <= x) & (x < gt[2]) & (gt[1] <= y) & (y < gt[3])

    centers = inside(cx, cy)
    count = {str(s): int(np.count_nonzero(centers & (levels == k))) for k, s in enumerate(_LEVELS)}
    boxes = native.astype(np.float64, copy=False)
    size = boxes[:, 2:] - boxes[:, :2]
    gt_size = gt[2:] - gt[:2]
    shared = np.minimum(boxes[:, 2:], gt[2:]) - np.maximum(boxes[:, :2], gt[:2])
    inter = shared.clip(min=0).prod(axis=1)
    iou = inter / (gt_size.prod() + size.prod(axis=1) - inter)
    geometry = iou >= .5
    labels = raw[4:].argmax(axis=0)
    scores = raw[12]
    top = geometry & (labels == 8)
    cutoff = float(np.float32(cut))
    mid = boxes[:, :2] + size * .5
    local = (centers | inside(mid[:, 0], mid[:, 1])) & (size <= 2 * gt_size).all(axis=1)
    neighbor = (inter > 0) & local & ~geometry & (labels == 8)

    def point(i):
        k = int(levels[i])
        rival = int(raw[4:12, i].argmax())
        score, other = float(scores[i]), float(raw[4 + rival, i])
        return dict(anchor=int(i), level=k, stride=_LEVELS[k], y=int(ys[i]), x=int(xs[i]),
                    center=[float(cx[i]), float(cy[i])], inside=bool(centers[i]), box=boxes[i].tolist(),
                    iou=float(iou[i]), peak=score, winner=int(labels[i]), rival=rival, rival_score=other,
                    margin=score - other, shortfall=cutoff - score)

    def peak(mask):
        ids = np.flatnonzero(mask)
        return point(ids[scores[ids].argmax()]) if len(ids) else None

    best = point(iou.argmax())
    selected = peak(top)
    return dict(geometry=int(geometry.sum()), top=int(top.sum()), passed=int((top & (scores >= cutoff)).sum()),
                centers=int(centers.sum()), centers_by_stride=count, best_iou=best["iou"], best=best,
                competing=peak(geometry & (labels != 8)), neighbor=peak(neighbor),
                **(selected if selected is not None else dict.fromkeys(best)))
