"""Window-level gate for the isolated P1 + safe 3x night replay."""

from typing import Literal

ZoomSchedule = Literal["full", "always", "delayed"]


def zoom_enabled(
    schedule: ZoomSchedule,
    *,
    window_start: int,
    last_warmup_batch: int,
) -> bool:
    """Permit safe zoom for this entire accumulation window.

    Both indices are global and zero-based. The final warmup batch is inclusive
    (-1 means no warmup). An open window must retain its original start across
    dataset passes. Eligibility still depends on the original eight-class boxes.
    """
    if type(window_start) is not int or window_start < 0:
        raise ValueError("Invalid accumulation window start")
    if type(last_warmup_batch) is not int or last_warmup_batch < -1:
        raise ValueError("Invalid warmup boundary")
    if schedule == "full":
        return False
    if schedule == "always":
        return True
    if schedule == "delayed":
        return window_start > last_warmup_batch
    raise ValueError("Unknown night zoom schedule")
