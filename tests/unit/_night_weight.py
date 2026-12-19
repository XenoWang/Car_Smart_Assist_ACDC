"""Loss weighting diagnostics for frozen night images. No trainer configuration."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch


# Values are (all foreground terms including localization, background classification).
WEIGHTS = {
    "reference": (1., 1.),
    "all95": (.95, .95),
    "all75": (.75, .75),
    "all50": (.50, .50),
    "bg75": (1., .75),
    "bg50": (1., .50),
}


@contextmanager
def weighted_terms(base, extra, name):
    """Weight the loss cells before AMP backward. Never mutate original targets or divisors."""
    if name not in WEIGHTS or extra.ndim != 1 or extra.dtype != torch.bool:
        raise ValueError("Invalid night weight or source mask")
    foreground, background = WEIGHTS[name]
    seen = {}
    with ExitStack() as stack:
        def boxes(_module, args):
            if len(args) != 7 or "boxes" in seen:
                raise RuntimeError("Unexpected box objective")
            seen["boxes"] = True
            if foreground == 1.:
                return None
            # The obstacle restoration pre-hook already produced its weighted score copy.
            scores = args[4].clone()
            scores[extra] *= foreground
            return (*args[:4], scores, *args[5:])

        def assigned(_module, _args, output):
            if seen:
                raise RuntimeError("Repeated assignment")
            fg = output[3].bool()
            if fg.shape != output[2].shape[:2] or len(fg) != len(extra):
                raise ValueError("Inconsistent anchor masks")
            seen.update(fg=fg, index=output[4].long())
            # Register after the joint criterion installed its own restoration hook.
            if foreground != 1.:
                stack.callback(base.bbox_loss.register_forward_pre_hook(boxes).remove)

        def classification(_module, _args, cells):
            if "fg" not in seen or "classification" in seen:
                raise RuntimeError("Missing assignment or repeated classification")
            seen["classification"] = True
            if name == "reference":
                return None
            if cells.shape[:2] != seen["fg"].shape or cells.shape[-1] != 9:
                raise ValueError("Inconsistent classification layout")
            coeff = torch.where(seen["fg"], foreground, background)
            return cells * torch.where(extra[:, None], coeff, 1.).unsqueeze(-1)

        stack.callback(base.assigner.register_forward_hook(assigned).remove)
        stack.callback(base.bce.register_forward_hook(classification).remove)
        yield seen
        if "classification" not in seen:
            raise RuntimeError("Missing classification")
        if foreground != 1. and seen["fg"].any() and "boxes" not in seen:
            raise RuntimeError("Missing box weighting")


def score_signal(gradient, positive):
    """The negative derivative raises a logit. A soft positive may also push it down."""
    if gradient.shape != positive.shape or positive.dtype != torch.bool:
        raise ValueError("Inconsistent positive mask")
    g = gradient[positive].double()
    return torch.stack((g.square().sum(), (-g).clamp_min(0).sum(), g.clamp_min(0).sum(),
                        (g == 0).sum().double()))


def matched_boxes(classes, xywh, assigned, cls):
    """Report coverage of actual loss-input boxes, including those receiving no positive."""
    if xywh.shape != (len(classes), 4) or assigned.ndim != 1 or assigned.dtype != torch.long:
        raise ValueError("Inconsistent target layout")
    if assigned.numel() and ((assigned < 0).any() or (assigned >= len(classes)).any()):
        raise ValueError("Anchor points at a missing target")
    if not (classes[assigned] == cls).all():
        raise ValueError("Anchor class mismatch")
    area = xywh[:, 2:].double().prod(1) * 960**2
    flags = torch.zeros(len(classes), dtype=torch.bool, device=classes.device)
    flags[assigned.unique()] = True
    counts = {}
    masks = {}
    for group, condition in (("all", classes == cls), ("lt256", (classes == cls) & (area < 256)),
                             ("lt64", (classes == cls) & (area < 64))):
        counts[group] = (int(condition.sum()), int((condition & flags).sum()))
        masks[group] = condition[assigned]
    return counts, masks
