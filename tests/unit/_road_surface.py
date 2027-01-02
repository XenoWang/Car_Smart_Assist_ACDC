"""Frozen, image-only diagnostics for the extra mirror-window detections."""

from numbers import Real

import numpy as np


def _longest_chain(mask, minimum):
    """Length in consecutive rows of the longest chain of intersecting spans."""
    previous = []
    longest = 0
    # Adjacent spans must share at least one pixel column, not just an endpoint.
    transitions = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    for row in transitions:
        current = []
        for start, end in np.flatnonzero(row).reshape(-1, 2):
            if end - start < minimum:
                continue
            length = 1 + max((n for l, r, n in previous if start < r and l < end), default=0)
            current.append((start, end, length))
            longest = max(longest, length)
        previous = current
    return longest


def inspect_patch(rgb, box):
    """Observe native RGB luminance, without model scores, labels or location metadata."""
    if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3
            or rgb.dtype != np.uint8):
        raise ValueError("Expected a native RGB byte image")
    if (not isinstance(box, (list, tuple, np.ndarray)) or np.shape(box) != (4,)
            or any(not isinstance(x, Real) or isinstance(x, (bool, np.bool_)) for x in box)):
        raise ValueError("Expected four numeric coordinates")
    coords = np.asarray(box, dtype=np.float64)
    x, y, r, b = coords
    h, w = rgb.shape[:2]
    if not np.isfinite(coords).all() or not (0 <= x < r <= w and 0 <= y < b <= h):
        raise ValueError("Invalid native rectangle")

    # The half-open box contains pixel i precisely when left <= i + .5 < right.
    x, y, r, b = np.ceil(coords - .5).astype(int).tolist()
    width, height = r - x, b - y
    flank, foot = (width + 1) // 2, (height + 2) // 3
    sizes = dict(pixels=width * height, rows=height, cols=width)
    if width < 3 or height < 3 or x < flank or r + flank > w or b + foot > h:
        return dict(**sizes, observable=False, positive=None, negative=None, run=None,
                    dark_pixels=None, foot_pixels=None, dark=False,
                    bright=False, ridge=False, guarded=False)

    # Do all comparisons in milli-luma. Medians and deviations in these units
    # are binary-exact even for even sample counts. Return sums in byte units.
    region = rgb[y:b + foot, x - flank:r + flank].astype(np.int32)
    luma = region @ np.array([299, 587, 114], dtype=np.int32)
    core = luma[:height, flank:flank + width]
    sides = np.stack((luma[:height, :flank], luma[:height, -flank:]))
    medians = np.median(sides, axis=2, keepdims=True)
    deviations = np.median(np.abs(sides - medians), axis=2, keepdims=True)
    margin = np.maximum(1000, 2 * deviations.max(axis=0))
    high = core - medians.max(axis=0) - margin
    low = medians.min(axis=0) - core - margin
    positive = float(high.clip(min=0).sum())
    negative = float(low.clip(min=0).sum())
    bright = positive > negative
    run = _longest_chain(high > 0, (width + 4) // 5)
    ridge = bright and 2 * run > height

    below = np.median(luma[height:, flank:flank + width])
    shadow = (low[-foot:] > 0) & (core[-foot:] < below - margin[-foot:])
    dark_pixels = int(np.count_nonzero(shadow))
    dark = 4 * dark_pixels >= foot * width
    return dict(**sizes, observable=True, positive=positive / 1000, negative=negative / 1000,
                run=run, dark_pixels=dark_pixels, foot_pixels=foot * width, dark=dark,
                bright=bright, ridge=ridge, guarded=ridge and not dark)
