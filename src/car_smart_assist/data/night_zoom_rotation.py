"""Preassign a single safe 3x exposure per image over three warmup passes."""

from collections.abc import Iterable, Mapping, Sequence
from hashlib import sha256
from typing import Literal

from .night_safe_zoom import NightAnnotation, choose_safe_pivot
from .night_zoom_schedule import zoom_enabled

NightSource = Literal["local", "external"]
WARMUP_PASSES = 3


def plan_rotation(
    images: Iterable[tuple[str, NightSource, Sequence[NightAnnotation]]],
) -> dict[str, int]:
    """Return zero-based pass numbers for safe training images only.

    Use canonical dataset-relative IDs, never loader order or model results.
    A contiguous stratum gets either floor(n/3) or ceil(n/3) images per
    pass. Keep cycling across strata to balance the sources and total too.
    """
    seen: set[str] = set()
    ranked = []
    for image, source, labels in images:
        if not isinstance(image, str) or not image or image in seen:
            raise ValueError("Expected distinct nonempty training image IDs")
        seen.add(image)
        if source not in ("local", "external"):
            raise ValueError("Unknown night image source")
        pivot, _ = choose_safe_pivot(labels)
        if pivot is None:
            continue
        tiny = [r for r in labels if r["category"] in (0, 5) and r["raw_area"] < 64]
        classes = tuple(sorted({r["category"] for r in tiny}))
        ranked.append(
            (
                source,
                classes,
                -len(tiny),
                min(r["raw_area"] for r in tiny),
                sha256(image.encode("utf-8")).digest(),
                image,
            )
        )
    return {row[-1]: i % WARMUP_PASSES for i, row in enumerate(sorted(ranked))}


def rotation_slots(
    plan: Mapping[str, int],
    images: Sequence[str],
    *,
    pass_index: int,
    window_start: int,
    last_warmup_batch: int,
) -> tuple[int, ...]:
    """Route individual image slots, keeping full release locked to a window.

    Before release each image can zoom only on its assigned pass. In particular,
    a fourth pass starting in a crossing window cannot repeat the first pass.
    """
    if type(pass_index) is not int or pass_index < 0:
        raise ValueError("Invalid replay pass")
    released = zoom_enabled(
        "delayed", window_start=window_start, last_warmup_batch=last_warmup_batch
    )
    selected = []
    for slot, image in enumerate(images):
        if image not in plan:
            continue
        assigned = plan[image]
        if type(assigned) is not int or not 0 <= assigned < WARMUP_PASSES:
            raise ValueError("Invalid assigned warmup pass")
        if released or pass_index == assigned:
            selected.append(slot)
    return tuple(selected)
