"""One-call probability precision control for a frozen joint detection loss."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor, nn


@contextmanager
def fp32_assignment(assigner: nn.Module, logits: Tensor) -> Iterator[None]:
    """Use detached FP32 sigmoid scores only for this assignment.

    Supply the classification logits from the same half-precision forward pass,
    in [image, anchor, class] order. The original BCE and box inputs stay intact.
    Use a private loss instance, never a module shared by concurrent callers.
    """
    if logits.ndim != 3 or logits.shape[-1] != 9 or not logits.numel():
        raise ValueError("Expected nonempty joint logits with nine classes")
    if logits.dtype != torch.float16 or not torch.isfinite(logits).all():
        raise ValueError("Expected finite FP16 logits")
    source = logits.detach()
    used = False

    def substitute(_module: nn.Module, args: tuple) -> tuple:
        nonlocal used
        if used or len(args) != 6:
            raise RuntimeError("Expected exactly one six-input assignment")
        used = True
        native = args[0]
        if (
            native.shape != source.shape
            or native.device != source.device
            or native.dtype != source.dtype
            or native.requires_grad
        ):
            raise ValueError("Incompatible assignment scores")
        if not torch.equal(native, source.sigmoid()):
            raise ValueError("Scores do not match the supplied logits")
        # Upcasting native would leave already-rounded probabilities at zero.
        with torch.autocast(device_type=source.device.type, enabled=False):
            return (source.float().sigmoid(), *args[1:])

    handle = assigner.register_forward_pre_hook(substitute, prepend=True)
    try:
        yield
        if not used:
            raise RuntimeError("Missing assignment")
    finally:
        handle.remove()
