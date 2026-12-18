"""Keep obstacle terms independent of *additional* traffic images in a joint batch."""
from __future__ import annotations

from contextlib import ExitStack

import torch

MODES = ("original_v1", "original_capped_v1")


def obstacle_multipliers(scores, extra, road, mode):
    """Compensate n / max(sum(scores), 1) only on original road-source rows."""
    if mode not in MODES:
        raise ValueError("Invalid obstacle normalization mode")
    if (scores.ndim != 3 or scores.shape[0] == 0 or extra.shape != scores.shape[:1]
            or road.shape != extra.shape or extra.dtype != torch.bool or road.dtype != torch.bool):
        raise ValueError("Invalid obstacle normalization inputs")
    if (road & extra).any():
        raise ValueError("A night extra cannot be an obstacle source")
    # The assigner is detached. Never create a gradient through a loss denominator.
    scores = scores.detach()
    original = ~extra
    full_sum = scores.sum().clamp_min(1).float()
    base_sum = scores[original].sum().clamp_min(1).float()
    factor = (original.sum().float() / len(extra)) * (full_sum / base_sum)
    if mode == "original_capped_v1":
        factor = factor.clamp_max(2.)
    return torch.where(road, factor, 1.)


def normalized_joint_loss(base, predictions, batch, extra, road, obstacle_class, mode):
    """Adapt the pinned v8 loss for one call, preserving its assignment and gains.

    The assigner produces the uncast scores used for the common divisor. The box
    criterion uses those scores only as foreground weights for both IoU and DFL.
    Do not scale classification targets, reassign boxes or modify vendor state on disk.
    """
    if not extra.any() or not road.any():
        return base(predictions, batch)

    factors = None
    box_called = False
    assigned = None

    def capture(_module, _args, output):
        nonlocal factors, assigned
        if factors is not None:
            raise RuntimeError("Expected one joint assignment")
        assigned = output[2]
        if assigned.shape[-1] != 9 or obstacle_class != 8:
            raise ValueError("Obstacle normalization requires the joint nine-class head")
        factors = obstacle_multipliers(assigned, extra, road, mode)
        # Preserve the original source weights and all eight traffic terms, even
        # the mutually exclusive traffic negatives on obstacle foreground.
        weights = base.bce.weights.expand(-1, 1, assigned.shape[-1]).clone()
        weights[:, 0, obstacle_class] *= factors
        base.bce.weights = weights

    def reweight_boxes(_module, args):
        nonlocal box_called
        if factors is None or box_called or len(args) != 7 or args[4] is not assigned:
            raise RuntimeError("Unexpected joint box loss interface")
        box_called = True
        weighted = assigned.clone()
        weighted[..., obstacle_class] *= factors[:, None]
        return (*args[:4], weighted, *args[5:])

    # Scope both adapters to this invocation, including batches with no foreground.
    # The ordinary criterion remains usable for validation and for the next batch.
    weights = base.bce.weights
    try:
        with ExitStack() as stack:
            stack.callback(base.assigner.register_forward_hook(capture).remove)
            stack.callback(base.bbox_loss.register_forward_pre_hook(reweight_boxes).remove)
            result = base(predictions, batch)
            if assigned is None or (not box_called and assigned[..., obstacle_class].any()):
                raise RuntimeError("Expected obstacle normalization was bypassed")
            return result
    finally:
        base.bce.weights = weights
