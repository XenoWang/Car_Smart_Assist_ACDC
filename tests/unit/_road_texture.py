"""Native-pixel diagnostics only. Neither masks nor controls enter detector ranking."""

import numpy as np


def _rect(box, shape):
    coords = np.asarray(box, dtype=np.float64)
    if coords.shape != (4,) or not np.isfinite(coords).all():
        raise ValueError("Expected four finite coordinates")
    x, y, r, b = coords
    h, w = shape
    if not (0 <= x < r <= w and 0 <= y < b <= h):
        raise ValueError("Invalid native rectangle")
    return coords


def _centers(rect):
    # l <= i + 0.5 < r, with an exclusive upper slice endpoint.
    x, y, r, b = np.ceil(rect - .5).astype(int)
    if x == r or y == b:
        raise ValueError("No pixel centers in rectangle")
    return x, y, r, b


def _check_mask(semantic):
    if semantic.ndim != 2 or semantic.dtype != np.uint8:
        raise ValueError("Expected a single native uint8 label plane")


def texture(rgb, semantic, box):
    """BT.601 luma in byte units, within-box differences and a clipped 2x surround."""
    _check_mask(semantic)
    if rgb.shape != (*semantic.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("RGB and labels must share native geometry")
    rect = _rect(box, semantic.shape)
    x, y, r, b = _centers(rect)
    half = (rect[2:] - rect[:2]) / 2
    h, w = semantic.shape
    outer = np.clip(rect + np.r_[-half, half], 0, [w, h, w, h])
    left, top, right, bottom = _centers(outer)
    lum = rgb[top:bottom, left:right] @ np.array([.299, .587, .114])
    inside = np.s_[y - top:b - top, x - left:r - left]
    sample = lum[inside]
    ring = np.ones(lum.shape, bool)
    ring[inside] = False
    surround = semantic[top:bottom, left:right][ring]
    means = float(sample.mean())
    dx, dy = np.diff(sample, axis=1), np.diff(sample, axis=0)
    count = dx.size + dy.size
    gradient = float((np.abs(dx).sum() + np.abs(dy).sum()) / count) if count else None
    contrast = abs(means - float(lum[ring].mean())) if surround.size else None
    if not np.isin(surround, [1, 2, 255]).all():
        raise ValueError("Unexpected surround label")
    return dict(pixels=sample.size, mean=means, std=float(sample.std()), gradient=gradient,
                contrast=contrast, ring_pixels=surround.size,
                ring_road=float((surround == 1).mean()) if surround.size else None,
                ring_obstacle=float((surround == 2).mean()) if surround.size else None,
                ring_unknown=float((surround == 255).mean()) if surround.size else None)


def negative(semantic, box, excluded, bounds):
    """Find a score-blind translation. Minimize |dy| then |dx|, ties left then up."""
    _check_mask(semantic)
    seed = _rect(box, semantic.shape)
    x, y, r, b = seed
    left, top, right, bottom = _rect(bounds, semantic.shape)
    if not (left <= x < r <= right and top <= y < b <= bottom):
        raise ValueError("Source outside originating view")
    omit = [seed, *(_rect(other, semantic.shape) for other in excluded)]
    x0, y0, x1, y1 = _centers(seed)
    dx = np.arange(int(np.ceil(left - x)), int(np.floor(right - r)) + 1)
    dx = dx[np.argsort(np.abs(dx), kind="stable")]
    # One vertical prefix sum then one horizontal scan per tested row. No
    # per-candidate image copies or (H,W,box_height,box_width) sliding windows.
    bad = np.zeros((semantic.shape[0] + 1, semantic.shape[1]), np.int32)
    np.cumsum(semantic != 1, axis=0, dtype=np.int32, out=bad[1:])
    column = np.zeros(semantic.shape[1] + 1, np.int32)
    for distance in range(int(max(y - top, bottom - b)) + 1):
        choices = []
        for dy in ((-distance, distance) if distance else (0,)):
            if y + dy < top or b + dy > bottom:
                continue
            np.cumsum(bad[y1 + dy] - bad[y0 + dy], out=column[1:])
            free = column[x1 + dx] == column[x0 + dx]
            for l, t, u, v in omit:
                if y + dy < v and b + dy > t:
                    free &= (r + dx <= l) | (x + dx >= u)
            if free.any():
                choices.append((int(np.argmax(free)), dy))
        if choices:
            idx, dy = min(choices)
            shift = int(dx[idx])
            return (seed + [shift, dy, shift, dy]).tolist()
    return None
