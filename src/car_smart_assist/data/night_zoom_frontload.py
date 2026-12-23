"""First-pass-only warmup exposure for the isolated safe 3x comparison."""

from .night_zoom_schedule import zoom_enabled


def frontload_enabled(
    *,
    batch_index: int,
    batches_per_pass: int,
    window_start: int,
    last_warmup_batch: int,
) -> bool:
    """Allow all geometrically eligible slots on pass zero and after release.

    The first exposure follows the global batch index, even inside a window
    spanning two passes. Full release follows the window start so a window
    containing the last warmup batch cannot release early. Neither transition
    flushes the accumulator. Image order seeds can repeat across passes.
    """
    if type(batch_index) is not int or batch_index < 0:
        raise ValueError("Invalid global batch index")
    if type(batches_per_pass) is not int or batches_per_pass <= 0:
        raise ValueError("Invalid replay pass length")
    released = zoom_enabled(
        "delayed", window_start=window_start, last_warmup_batch=last_warmup_batch
    )
    if window_start > batch_index:
        raise ValueError("Accumulation window starts after the current batch")
    return batch_index < batches_per_pass or released
