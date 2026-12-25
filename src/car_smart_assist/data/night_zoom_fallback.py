"""Geometry-only fallback for the existing 1152 safe night view. No routing changes."""

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .night_safe_zoom import NightAnnotation, choose_safe_pivot

if TYPE_CHECKING:
    import torch

SCALES = (3.0, 2.0, 1.5, 1.25)
WIDTH, HEIGHT, PAD = 1152, 648, 252
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class NightView:
    """Integer crop origin in the enlarged, unpadded content."""

    scale: float = 1.0
    left: int = 0
    top: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.scale, bool) or self.scale not in (*SCALES, 1.0):
            raise ValueError("Unsupported night zoom scale")
        for start, extent in ((self.left, WIDTH), (self.top, HEIGHT)):
            if type(start) is not int or not 0 <= start <= extent * (self.scale - 1):
                raise ValueError("Crop outside image content")
            if self.scale == 3 and start % 12:
                raise ValueError("Expected the original safe 3x pivot lattice")

    @property
    def source_box(self) -> Box:
        """Padded input edge coordinates. At 1.25x the field of view is fractional."""
        return (
            self.left / self.scale,
            PAD + self.top / self.scale,
            (self.left + WIDTH) / self.scale,
            PAD + (self.top + HEIGHT) / self.scale,
        )

    def project(self, box: Box) -> Box:
        """Map continuous box edges. Do not trim annotations to a partial view."""
        x, y, right, bottom = box
        if self.scale == 1:
            projected = box
        elif self.scale == 3:
            # Preserve the exact original crop-then-resize arithmetic.
            l, t, _, _ = self.source_box
            projected = ((x - l) * 3, PAD + (y - t) * 3, (right - l) * 3, PAD + (bottom - t) * 3)
        else:
            projected = (
                x * self.scale - self.left,
                (y - PAD) * self.scale - self.top + PAD,
                right * self.scale - self.left,
                (bottom - PAD) * self.scale - self.top + PAD,
            )
        l, t, r, b = projected
        if not (0 <= l < r <= WIDTH and PAD <= t < b <= PAD + HEIGHT):
            raise ValueError("Truncated night annotation")
        return projected

    def render(self, image: "torch.Tensor") -> "torch.Tensor":
        """Apply identical geometry to a byte CHW canvas, leaving both pads untouched."""
        import torch
        import torch.nn.functional as functional

        if image.shape != (3, WIDTH, WIDTH) or image.dtype != torch.uint8:
            raise ValueError("Expected a three-channel 1152 byte canvas")
        result = image.clone()
        if self.scale == 1:
            return result
        if self.scale == 3:
            l, t, r, b = map(int, self.source_box)
            content = image[:, t:b, l:r]
            size = (HEIGHT, WIDTH)
        else:
            content = image[:, PAD : PAD + HEIGHT]
            # All lower scales give integral output sizes, even 5/4.
            size = (int(HEIGHT * self.scale), int(WIDTH * self.scale))
        pixels = functional.interpolate(
            content[None].float(), size=size, mode="bilinear", align_corners=False
        )[0]
        if self.scale != 3:
            pixels = pixels[:, self.top : self.top + HEIGHT, self.left : self.left + WIDTH]
        result[:, PAD : PAD + HEIGHT] = pixels.round().clamp(0, 255).to(image.dtype)
        return result


def normalized_boxes(boxes: Sequence[Box]) -> np.ndarray:
    """Encode projected edges in original ID order for the square detector input."""
    values = [
        ((x + r) / (2 * WIDTH), (y + b) / (2 * WIDTH), (r - x) / WIDTH, (b - y) / WIDTH)
        for x, y, r, b in boxes
    ]
    return np.asarray(values, dtype=np.float32).reshape(-1, 4)


def _offset(lo: float, hi: float, extent: int, scale: float) -> int | None:
    # The view [start, start + extent] must enclose the entire scaled envelope.
    span = int(extent * (scale - 1))
    first = max(0, math.ceil(hi * scale - extent))
    last = min(span, math.floor(lo * scale))
    if first > last:
        return None
    return min(last, max(first, span // 2))


def _usable(width: float, height: float) -> bool:
    short, long = sorted((width, height))
    return short > 2 and long < 100 * short


def iter_fallback_candidates(
    items: Sequence[NightAnnotation], *, minimum: float
) -> Iterator[tuple[float, NightView | None, str]]:
    """Yield each rung in priority order. Every crop uses the original canvas.

    A valid 3x pivot ends the search. For lower scales the caller can stop at
    the first geometric success or ask for the next rung after a center veto.
    """
    if minimum not in SCALES:
        raise ValueError("Unsupported minimum night zoom")
    pivot, reason = choose_safe_pivot(items)
    if pivot is not None:
        yield 3.0, NightView(3.0, 2 * pivot[0], 2 * pivot[1]), reason
        return
    yield 3.0, None, reason
    if reason == "no_tiny" or minimum == 3:
        return

    boxes = [r["canvas"] for r in items]
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes) - PAD
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes) - PAD
    for scale in SCALES[1 : SCALES.index(minimum) + 1]:
        left = _offset(x1, x2, WIDTH, scale)
        top = _offset(y1, y2, HEIGHT, scale)
        if left is None or top is None:
            yield scale, None, "no_window"
            continue
        view = NightView(scale, left, top)
        projected = [view.project(b) for b in boxes]
        if not all(_usable(r - x, b - y) for x, y, r, b in projected):
            yield scale, None, "size_or_aspect"
            continue
        # Borderline small boxes must also survive actual float32 xywh storage.
        encoded = normalized_boxes(projected) * WIDTH
        half = encoded[:, 2:] / 2
        sides = (encoded[:, :2] + half) - (encoded[:, :2] - half)
        if not all(_usable(float(w), float(h)) for w, h in sides):
            yield scale, None, "float32_filter"
            continue
        yield scale, view, "zoom"


def choose_fallback(
    items: Sequence[NightAnnotation], *, minimum: float
) -> tuple[NightView, tuple[tuple[float, str], ...]]:
    """Select the first geometric success, without any center-based veto."""
    trace = []
    for scale, candidate, reason in iter_fallback_candidates(items, minimum=minimum):
        trace.append((scale, reason))
        if candidate is not None:
            return candidate, tuple(trace)
    return NightView(), tuple(trace)
