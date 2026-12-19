"""Geometry-only view selection for the frozen 1152 night comparison."""

import math
from collections.abc import Sequence
from typing import TypedDict


class NightAnnotation(TypedDict):
    """One original annotation, before the loader drops short boxes."""

    category: int
    canvas: tuple[float, float, float, float]  # padded xyxy
    raw_area: float  # area at reference long side 960


def _axis(start: float, end: float, extent: int) -> int | None:
    """Nearest feasible pivot on the six-pixel lattice, in content coordinates."""
    # A pivot 6i gives the 3x window [4i, 4i + extent/3] within the 2x
    # window [3i, 3i + extent/2]. It suffices to contain the union in 3x.
    first = max(0, math.ceil((end - extent // 3) / 4))
    last = min(extent // 6, math.floor(start / 4))
    if first > last:
        return None
    return 6 * min(last, max(first, extent // 12))


def choose_safe_pivot(items: Sequence[NightAnnotation]) -> tuple[tuple[int, int] | None, str]:
    """Choose one shared pivot or use both original views.

    Only the trigger is class- and area-specific. Every annotated object constrains
    the crop, including objects omitted from the original loss by size filtering.
    The caller supplies training night annotations on the 1152 x 648 content
    with 252 rows of padding above and below. Invalid annotations are errors.
    """
    left, top, right, bottom = 1152.0, 900.0, 0.0, 252.0
    has_tiny = False
    usable = True
    for item in items:
        category, area = item["category"], item["raw_area"]
        x1, y1, x2, y2 = item["canvas"]
        if (
            isinstance(category, bool)
            or category not in range(8)
            or not math.isfinite(area)
            or area <= 0
            or not (0 <= x1 < x2 <= 1152 and 252 <= y1 < y2 <= 900)
        ):
            raise ValueError("Invalid original night annotation")
        if category in (0, 5) and area < 64:
            has_tiny = True
        short, long = sorted((x2 - x1, y2 - y1))
        # The 2x short side is the smaller one. Both scales preserve aspect ratio.
        if short * 2 <= 2 or long >= 100 * short:
            usable = False
        left, top = min(left, x1), min(top, y1)
        right, bottom = max(right, x2), max(bottom, y2)

    if not has_tiny:
        return None, "no_tiny"
    if not usable:
        return None, "size_or_aspect"
    x = _axis(left, right, 1152)
    y = _axis(top - 252, bottom - 252, 648)
    if x is None or y is None:
        return None, "no_common_window"
    return (x, y), "zoom"
