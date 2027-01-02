"""Post-selection ablations for mirror supplements. Original E rows are immutable."""

import numpy as np

from _road_surface import inspect_patch
from _road_views import _validate


REJECT = {"P": "bright", "R": "ridge", "G": "guarded"}


def inspect_additions(rgb, original, proposed):
    """Recover the E subsequence by exact value, not by overlap or class alone."""
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected original RGB pixels")
    h, w = rgb.shape[:2]
    for boxes in (original, proposed):
        _validate(boxes, w, h)
        if (boxes[1:, 4] > boxes[:-1, 4]).any():
            raise ValueError("Unordered input")
    base = []
    extra = {}
    occupied = [d for d in original if d[5] == 8]
    for i, d in enumerate(proposed):
        if len(base) < len(original) and np.array_equal(d, original[len(base)]):
            base.append(i)
            continue
        x, y, r, b, _, category = d.tolist()
        if category != 8 or x >= r or y >= b:
            raise ValueError("Only valid obstacle supplements are allowed")
        if any(x <= a[2] and y <= a[3] and r >= a[0] and b >= a[1] for a in occupied):
            raise ValueError("Supplement touches an occupied obstacle")
        occupied.append(d)
        extra[i] = inspect_patch(rgb, [x, y, r, b])
    if len(base) != len(original):
        raise ValueError("Original detection changed or missing")
    return base, extra


def retain(arm, proposed, extra):
    """Drop no baseline rows. Never reconsider a previously rejected proposal."""
    if arm not in REJECT:
        raise ValueError("Unknown experiment")
    kept = [i for i in range(len(proposed)) if i not in extra or not extra[i][REJECT[arm]]]
    return proposed[kept].copy(), kept
