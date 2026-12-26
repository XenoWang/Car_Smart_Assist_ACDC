"""Local stride-16 output VJPs. No accumulation, clipping or parameter updates."""

import math

import numpy as np
import torch


def _masks(fg, positive, signed):
    fg, positive = np.asarray(fg), np.asarray(positive)
    for mask in (fg, positive):
        if mask.dtype != np.bool_ or mask.shape != (72 * 72,):
            raise ValueError("Expected a flat stride-16 boolean mask")
    if (positive & ~fg).any():
        raise ValueError("Positive outside foreground")
    y = np.arange(72 * 72) // 72 * 16 + 8
    bg = ~fg & (y >= 252) & (y < 900)
    if (signed[bg] < 0).any():
        raise ValueError("Negative content background derivative")
    down = positive & (signed > 0)
    # Padding by one cell prevents false neighbors at the ends of consecutive rows.
    padded = np.pad(down.reshape(72, 72), 1)
    adjacent = np.lib.stride_tricks.sliding_window_view(padded, (3, 3)).any(axis=(2, 3))
    near = adjacent.ravel()
    return dict(up=positive & (signed < 0), down=down, near_down=bg & near, other=bg & ~near)


def _compare(background, positive, jacobian, mass):
    # Positive is the actual signed loss gradient. J is the derivative of the
    # *mean logit* at those same points, without weighting by the loss.
    missing = dict(cosine=None, projection=None, negative_dot=None, per_mass=None)
    if background is None or positive is None:
        return missing
    dot = float(torch.dot(background, positive))
    b2 = float(torch.dot(background, background))
    p2 = float(torch.dot(positive, positive))
    change = -float(torch.dot(jacobian, background))
    return dict(
        cosine=dot / math.sqrt(b2 * p2) if b2 and p2 else None,
        projection=dot / p2 if p2 else None,
        negative_dot=change,
        per_mass=change / mass if mass else None,
    )


def directions(*, raw16, scaled16, slot, category, fg, owned_positive, probes, scale):
    """Compare four disjoint sources within one image and class before clipping.

    Indices are row-major and local to the 72x72 map. Projection uses the
    squared positive-gradient norm as denominator. A missing group has no
    direction. A present group with zero VJP still has a valid zero dot product.
    """
    if (raw16.ndim != 4 or raw16.shape[1:] != (73, 72, 72)
            or scaled16.shape != raw16.shape or scaled16.device != raw16.device
            or scaled16.dtype != raw16.dtype or not raw16.requires_grad):
        raise ValueError("Invalid stride-16 head or derivative tensor")
    if not 0 <= slot < len(raw16) or category not in (3, 6):
        raise ValueError("Invalid image slot or class")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid gradient scale")
    if set(probes) != {"stem", "backbone_end", "head16", "bias16"}:
        raise ValueError("Missing direction probe")
    params = tuple(probes.values())
    if (len(set(map(id, params))) != len(params) or probes["bias16"].shape != (9,)
            or not all(p.is_leaf and p.requires_grad and p.grad is None for p in params)):
        raise ValueError("Invalid or dirty probes")

    channel = 64 + category
    source = scaled16[slot, channel].detach()
    signed = source.flatten().double().cpu().numpy() / scale
    if not np.isfinite(signed).all():
        raise ValueError("Nonfinite output derivative")
    masks = _masks(fg, owned_positive, signed)

    def pull(mask, mean=False):
        if not mask.any():
            return dict.fromkeys(probes)
        weights = torch.zeros_like(raw16)
        selected = torch.as_tensor(mask.reshape(72, 72), device=raw16.device)
        weights[slot, channel] = selected if mean else source.masked_fill(~selected, 0)
        grads = torch.autograd.grad(raw16, params, grad_outputs=weights, retain_graph=True)
        divisor = int(mask.sum()) if mean else scale
        vectors = {k: g.detach().flatten().double() / divisor
                   for k, g in zip(probes, grads, strict=True)}
        if not all(torch.isfinite(v).all() for v in vectors.values()):
            raise ValueError("Nonfinite parameter VJP")
        # A final convolution bias enters every logit of its class with slope 1.
        # Allow a half-precision reduction and final rounding, not cross-class leakage.
        expected = torch.zeros_like(vectors["bias16"])
        expected[category] = 1.0 if mean else float(signed[mask].sum())
        torch.testing.assert_close(
            vectors["bias16"], expected, rtol=0.002, atol=2**-24 / divisor
        )
        return vectors

    gradients = {name: pull(mask) for name, mask in masks.items()}
    jacobians = {name: pull(masks[name], mean=True) for name in ("up", "down")}
    groups = {}
    for name, mask in masks.items():
        groups[name] = dict(
            indices=np.flatnonzero(mask).tolist(),
            count=int(mask.sum()),
            mass=float(np.abs(signed[mask]).sum()),
            norms={k: float(v.norm()) if v is not None else None
                   for k, v in gradients[name].items()},
        )
    pairs = {}
    for bg in ("near_down", "other"):
        for pos in ("up", "down"):
            pairs[f"{bg}__{pos}"] = {
                k: _compare(gradients[bg][k], gradients[pos][k], jacobians[pos][k],
                            groups[bg]["mass"])
                for k in probes
            }
    assert all(p.grad is None for p in params)
    return dict(
        slot=int(slot), category=int(category), scale=float(scale),
        probes={k: list(p.shape) for k, p in probes.items()},
        zero_indices=np.flatnonzero(owned_positive & (signed == 0)).tolist(),
        groups=groups, pairs=pairs,
    )
