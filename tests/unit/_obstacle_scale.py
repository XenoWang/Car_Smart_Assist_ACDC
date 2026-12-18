"""Independent measurements for the frozen mixed-precision replay tests."""
from __future__ import annotations

import math

import torch

from _obstacle_windows import retained


def window_stage(start, end):
    if start < 0 or end < start:
        raise ValueError("Invalid window bounds")
    if end < 1545:
        return "warmup"
    return "crossing" if start < 1545 else "steady"


def obstacle_reference(logits, target, in_roi, original_count, original_mass):
    """FP32 derivative using the same rounded BCE targets and frozen logits as AMP."""
    if logits.shape != target.shape or logits.shape != in_roi.shape or in_roi.dtype != torch.bool:
        raise ValueError("Unaligned obstacle coordinates")
    if original_count < 1 or not math.isfinite(original_mass) or original_mass < 0:
        raise ValueError("Invalid original batch")
    # Road-source weight 4, classification gain 0.5. A positive can lie outside the ROI.
    truth = target.to(logits.dtype).float()
    coefficient = 2.0 * original_count / max(1.0, original_mass)
    return torch.where(in_roi | (truth > 0), (logits.float().sigmoid() - truth) * coefficient, 0.0)


def signal_counts(reference, observed, positive):
    """Keep additive numerators and denominators. A true zero is never a lost derivative."""
    if reference.shape != observed.shape or reference.shape != positive.shape or positive.dtype != torch.bool:
        raise ValueError("Unaligned gradient measurements")
    if not (torch.isfinite(reference).all() and torch.isfinite(observed).all()):
        raise ValueError("Nonfinite signal")
    counts = {}
    for label, mask in (("positive", positive), ("background", ~positive)):
        ref, got = reference[mask].double(), observed[mask].double()
        lost = (ref != 0) & (got == 0)
        counts[label] = dict(nonzero=int((ref != 0).sum()), lost=int(lost.sum()),
                             reference_l1=float(ref.abs().sum()), lost_l1=float(ref[lost].abs().sum()),
                             absolute_error=float((ref - got).abs().sum()))
    return counts


def gradient_budget(original, kept, added, mixed):
    """Separate renormalization, direct addition, interaction and rounding in squared-norm units."""
    if any(t.shape != mixed.shape or t.device != mixed.device for t in (original, kept, added)):
        raise ValueError("Unaligned parameters")
    o, r, e, m = (t.detach().flatten().double() for t in (original, kept, added, mixed))
    oo, rr, ee, mm = [float(t.dot(t)) for t in (o, r, e, m)]
    if not all(math.isfinite(n) for n in (oo, rr, ee, mm)):
        return {"status": "nonfinite"}
    interaction = 2 * float(r.dot(e))
    error = float((m - (r + e)).norm())
    scale = math.sqrt(mm)
    relative = retained(error, scale)
    # Predeclared diagnostic precision: flag a closure error above 1% of the actual vector.
    status = "zero" if relative is None else ("ok" if relative <= .01 else "unresolved")
    return dict(status=status, original_norm=math.sqrt(oo), kept_norm=math.sqrt(rr),
                added_norm=math.sqrt(ee), mixed_norm=scale, delta_sq=mm-oo,
                original_change_sq=rr-oo, direct_sq=ee, interaction=interaction,
                residual_sq=mm-rr-ee-interaction, closure_norm=error, relative_closure=relative,
                kept_clip=min(1.0, 10.0 / (math.sqrt(rr) + 1e-6)))
