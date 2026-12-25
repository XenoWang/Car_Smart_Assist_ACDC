"""Per-image center protection for the isolated low-magnification night comparison."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .night_safe_zoom import NightAnnotation
from .night_zoom_fallback import (
    WIDTH,
    NightView,
    choose_fallback,
    iter_fallback_candidates,
    normalized_boxes,
)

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


@dataclass(frozen=True)
class GuardAttempt:
    """A rejected geometric rung has no candidate. A center veto retains the crop."""

    scale: float
    reason: str
    candidate: NightView | None
    lost_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class GuardedFallback:
    view: NightView
    attempts: tuple[GuardAttempt, ...]


def _protected_items(
    items: Sequence[AlignedNightAnnotation], whole_labels: np.ndarray
) -> list[AlignedNightAnnotation]:
    """Match loader identities once. Never use a rejected view as the next baseline."""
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

    original = _supported(whole)
    return [item for index, item in paired if original[index]]


def _lost_ids(
    candidate: NightView, protected: Sequence[AlignedNightAnnotation]
) -> tuple[int, ...]:
    if candidate.scale in (1.0, 3.0) or not protected:
        return ()
    projected = [candidate.project(item["canvas"]) for item in protected]
    after = _supported(_decode(normalized_boxes(projected)))
    lost = (
        item["raw_id"] for item, has_center in zip(protected, after, strict=True) if not has_center
    )
    return tuple(sorted(lost))


def choose_guarded_view(
    items: Sequence[AlignedNightAnnotation], whole_labels: np.ndarray
) -> GuardedView:
    """Select one safe view using only the current image and its training annotations.

    whole_labels contains float32 [class, cx, cy, width, height] rows in loader
    order, with normalized coordinates. Filtered raw boxes constrain the crop
    but cannot veto it for losing a grid center they never had in the loader.
    """
    candidate, _ = choose_fallback(items, minimum=1.25)
    return GuardedView(candidate, _lost_ids(candidate, _protected_items(items, whole_labels)))


def choose_guarded_fallback(
    items: Sequence[AlignedNightAnnotation], whole_labels: np.ndarray
) -> GuardedFallback:
    """Return the first eligible crop, or the whole image after exhausting lower rungs.

    Use the same raw annotations and float32 whole-image labels as choose_guarded_view.
    An original safe 3x selection is final. A veto at a lower scale never changes
    the reference set of protected labels.
    """
    protected = _protected_items(items, whole_labels)
    attempts = []
    for scale, candidate, reason in iter_fallback_candidates(items, minimum=1.25):
        if candidate is None:
            attempts.append(GuardAttempt(scale, reason, None))
            continue
        lost = _lost_ids(candidate, protected)
        attempts.append(GuardAttempt(scale, "lost_centers" if lost else reason, candidate, lost))
        if not lost:
            return GuardedFallback(candidate, tuple(attempts))
    return GuardedFallback(NightView(), tuple(attempts))
