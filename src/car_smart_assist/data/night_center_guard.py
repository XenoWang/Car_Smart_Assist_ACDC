"""Per-image center protection for the isolated low-magnification night comparison."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .night_safe_zoom import NightAnnotation
from .night_zoom_fallback import WIDTH, NightView, choose_fallback, normalized_boxes

_STRIDES = (8, 16, 32)
_EPS = 1e-9  # Same strict inclusion margin as the detector, in canvas pixels.


class AlignedNightAnnotation(NightAnnotation):
    """Raw identity and the matching whole-image label after loader filtering."""

    raw_id: int
    loaded_id: int | None


@dataclass(frozen=True)
class GuardedView:
    candidate: NightView
    lost_ids: tuple[int, ...]

    @property
    def view(self) -> NightView:
        """Return the whole image on any veto, without searching another scale."""
        return NightView() if self.lost_ids else self.candidate


def _decode(xywh: np.ndarray) -> np.ndarray:
    # Preserve float32 storage, scaling and edge arithmetic before testing strict bounds.
    pixels = xywh * np.float32(WIDTH)
    center = pixels[:, :2]
    half = pixels[:, 2:] * np.float32(0.5)
    return np.concatenate((center - half, center + half), axis=1)


def _supported(boxes: np.ndarray) -> np.ndarray:
    """Both axes must have an interior center on the same level."""
    edges = boxes.astype(np.float64)
    supported = np.zeros(len(edges), dtype=bool)
    for stride in _STRIDES:
        axis = np.arange(stride / 2, WIDTH, stride)
        first = np.searchsorted(axis, edges[:, :2] + _EPS, side="right")
        stop = np.searchsorted(axis, edges[:, 2:] - _EPS, side="left")
        supported |= (first < stop).all(axis=1)
    return supported


def choose_guarded_view(
    items: Sequence[AlignedNightAnnotation], whole_labels: np.ndarray
) -> GuardedView:
    """Select one safe view using only the current image and its training annotations.

    whole_labels contains float32 [class, cx, cy, width, height] rows in loader
    order, with normalized coordinates. Filtered raw boxes constrain the crop
    but cannot veto it for losing a grid center they never had in the loader.
    """
    candidate, _ = choose_fallback(items, minimum=1.25)
    if (
        whole_labels.ndim != 2
        or whole_labels.shape[1] != 5
        or whole_labels.dtype != np.float32
        or not np.isfinite(whole_labels).all()
        or (whole_labels[:, 3:] <= 0).any()
    ):
        raise ValueError("Invalid whole-image labels")

    whole = _decode(whole_labels[:, 1:])
    seen: set[int] = set()
    paired = []
    for item in items:
        raw, loaded = item["raw_id"], item["loaded_id"]
        if type(raw) is not int or raw < 0 or raw in seen:
            raise ValueError("Invalid original annotation identity")
        seen.add(raw)
        if loaded is None:
            continue
        if type(loaded) is not int or not 0 <= loaded < len(whole):
            raise ValueError("Invalid loaded annotation identity")
        if whole_labels[loaded, 0] != item["category"] or not np.allclose(
            whole[loaded], item["canvas"], atol=0.001, rtol=0
        ):
            raise ValueError("Whole-image annotation does not match original")
        paired.append((loaded, item))
    if sorted(index for index, _ in paired) != list(range(len(whole))):
        raise ValueError("Incomplete or duplicate whole-image mapping")

    # The existing 3x branch and the untouched full image have no new gate.
    if candidate.scale in (1.0, 3.0) or not paired:
        return GuardedView(candidate, ())
    original = _supported(whole)
    projected = [candidate.project(item["canvas"]) for _, item in paired]
    after = _supported(_decode(normalized_boxes(projected)))
    lost = tuple(
        item["raw_id"]
        for (index, item), has_center in zip(paired, after, strict=True)
        if original[index] and not has_center
    )
    return GuardedView(candidate, tuple(sorted(lost)))
