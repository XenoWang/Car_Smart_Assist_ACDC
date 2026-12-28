"""Positive-only branch gradients at the three independent Detect inputs.

Use the frozen full-image TAL assignment. A class term has one soft target
and seven traffic negatives. Exclude the obstacle channel for both sources.
No background, optimizer, accumulated batch or parameter gradient is involved.
"""

import math
from functools import lru_cache

import torch
from torch.nn import functional as F

LEVELS = (8, 16, 32)
LOSSES = ("bce", "true_bce", "ciou", "dfl")
BRANCHES = ("classification", "true_class")


def _direction(cls2, reg2, dot):
    if not all(map(math.isfinite, (cls2, reg2, dot))) or min(cls2, reg2) < 0:
        raise ValueError("Invalid gradient moment")
    a, b = math.sqrt(cls2), math.sqrt(reg2)
    cosine = dot / (a * b) if a and b else None
    if abs(dot) > (1 + 1e-10) * a * b:
        raise ValueError("Inconsistent gradient moments")
    return dict(class_norm=a, box_norm=b, dot=dot, cosine=cosine,
                conflict=None if cosine is None else cosine < 0)


def _summary(parts):
    """Combine moments as for vector concatenation, never average layer cosines."""
    result = dict(count=sum(p["count"] for p in parts))
    for name in LOSSES:
        result[name] = math.fsum(p[name] for p in parts) if parts else None
    for branch in BRANCHES:
        if parts:
            moments = [p[branch] for p in parts]
            result[branch] = _direction(*(math.fsum(axis) for axis in zip(*moments, strict=True)))
        else:
            result[branch] = dict.fromkeys(("class_norm", "box_norm", "dot", "cosine", "conflict"))
    return result


def _decode(logits, centers):
    """Decode unrounded xyxy in feature-cell units, retaining the regression graph."""
    bins = torch.arange(16, device=logits.device, dtype=logits.dtype)
    distances = logits.reshape(-1, 4, 16).softmax(-1) @ bins
    return torch.cat((centers - distances[:, :2], centers + distances[:, 2:]), 1)


def _losses(criterion, values, centers, gt, category, soft, denominator):
    reg, cls = values[:, :64], values[:, 64:72]
    scores = torch.zeros_like(cls)
    scores[:, category] = soft
    terms = F.binary_cross_entropy_with_logits(cls, scores, reduction="none")
    bce = terms.sum() * (0.5 / denominator)
    true_bce = terms[:, category].sum() * (0.5 / denominator)
    decoded = _decode(reg, centers)
    # Supply only these fixed positive locations. BboxLoss sums contributions
    # against the original full-image denominator even for this small subset.
    fg = torch.ones((1, len(values)), dtype=torch.bool, device=values.device)
    ciou, dfl = criterion(
        reg[None], decoded[None], centers, gt.expand(1, len(values), 4),
        scores[None], denominator, fg,
    )
    return (bce, true_bce, ciou * 7.5, dfl * 1.5), decoded


@lru_cache(maxsize=1)
def _criterion():
    # Defer vendor import until the real runner has isolated vendor settings.
    from ultralytics.utils.loss import BboxLoss

    criterion = BboxLoss(reg_max=16)
    # Independent analytic check on a concentric 8x8 target. Uniform bins
    # predict 7.5 per side, with d(left distance)/d(bin-0 logit) = -7.5/16.
    # The target bin is 4. CIoU center and aspect penalties have zero slope.
    z = torch.zeros((1, 73), requires_grad=True, device="cpu")
    losses, _ = _losses(criterion, z, z.new_tensor([[8, 8]]), z.new_tensor([4, 4, 12, 12]),
                        3, z.new_tensor([0.75]), 2.0)
    expected = [2 * math.log(2), math.log(2) / 4, 7.5 * (1 - 64 / 225) * 0.375,
                1.5 * math.log(16) * 0.375]
    torch.testing.assert_close(torch.stack(losses), z.new_tensor(expected), rtol=2e-6, atol=1e-7)
    g, = torch.autograd.grad(losses[0] + losses[2] + losses[3], z)
    # Raising bin 0 narrows the enclosing prediction. Thus 1 - 64/(15*width)
    # decreases, while the non-target DFL bin contributes +1/(4*16).
    slope = 0.375 * (-7.5 * (64 / 15**3) * (7.5 / 16) + 1.5 / 64)
    torch.testing.assert_close(g[0, [0, 67, 70, 72]], z.new_tensor([slope, -0.0625, 0.125, 0]),
                               rtol=2e-6, atol=1e-7)
    return criterion


def _moments(losses, shared):
    def vector(term):
        grad, = torch.autograd.grad(term, shared, retain_graph=True)
        return grad.detach().flatten().double()

    reg = vector(losses[2] + losses[3])
    pairs = {}
    for key, term in zip(BRANCHES, losses[:2], strict=True):
        cls = vector(term)
        pairs[key] = torch.stack((cls @ cls, reg @ reg, cls @ reg)).tolist()
    return pairs


def _part(raw, shared, stride, start, points, gt, category, gain, denominator):
    indices = [p["anchor"] - start for p in points]
    if min(indices) < 0 or max(indices) >= (1152 // stride) ** 2:
        raise ValueError("Anchor on wrong level")
    indices = torch.tensor(indices, device=raw.device, dtype=torch.long)
    values = raw[0].flatten(1).T[indices]
    centers = torch.stack((indices % raw.shape[-1], indices // raw.shape[-1]), dim=1) + 0.5
    soft = values.new_tensor([p["soft"] for p in points])
    if not ((soft > 0) & (soft <= 1)).all():
        raise ValueError("Expected positive soft scores")
    target = (values.new_tensor(gt, dtype=torch.float64) * gain + values.new_tensor([0, 252, 0, 252]))
    target = target.float() / stride
    losses, decoded = _losses(_criterion(), values, centers, target, category, soft, denominator)
    with torch.no_grad():
        # The archived boxes came through DFL convolution, xywh round-trip,
        # and inverse letterboxing. Compare on the 1152 canvas, before clipping.
        archived = values.new_tensor([p["decoded"] for p in points], dtype=torch.float64)
        reference = archived * gain + values.new_tensor([0, 252, 0, 252])
        torch.testing.assert_close(decoded.double() * stride, reference, rtol=0,
                                   atol=32 * 1152 * 2**-23)
        observed = values[:, 64 + category].double().sigmoid()
        probability = values.new_tensor([p["prob"] for p in points], dtype=torch.float64)
        torch.testing.assert_close(observed, probability, rtol=2e-6, atol=1e-35)
    bce_grad, = torch.autograd.grad(losses[0], values, retain_graph=True)
    with torch.no_grad():
        expected = values[:, 64:72].double().sigmoid()
        expected[:, category] -= soft.double()
        torch.testing.assert_close(bce_grad[:, 64:72].double(), expected * (0.5 / denominator),
                                   rtol=2e-6, atol=1e-7 / denominator)
        assert not bce_grad[:, :64].any() and not bce_grad[:, 72].any()
    result = _moments(losses, shared)
    result.update(zip(LOSSES, torch.stack(losses).detach().tolist(), strict=True))
    if not all(math.isfinite(result[k]) for k in LOSSES):
        raise ValueError("Nonfinite local loss")
    return dict(count=len(points), **result)


def compare_gradients(*, raw, shared, targets, assignments, gain, denominator):
    """Return per-target, per-level and concatenated positive branch directions."""
    denominator = float(denominator)
    if not math.isfinite(denominator) or denominator < 1 or gain not in (0.6, 0.9):
        raise ValueError("Invalid frozen gain or denominator")
    if len(raw) != 3 or len(shared) != 3 or len({id(x) for x in shared}) != 3:
        raise ValueError("Expected three separate levels")
    for y, x, stride in zip(raw, shared, LEVELS, strict=True):
        width = 1152 // stride
        if (y.shape != (1, 73, width, width) or x.ndim != 4 or x.shape[0] != 1
                or x.shape[-2:] != (width, width) or x.device != y.device
                or y.dtype != torch.float32 or x.dtype != torch.float32 or not x.is_leaf
                or not x.requires_grad or not y.requires_grad or x.grad is not None):
            raise ValueError("Invalid shared feature or branch graph")
    expected = {t["raw_id"] for t in targets if t["class_id"] in (3, 6)}
    if len(assignments) != len(expected) or {a["raw_id"] for a in assignments} != expected:
        raise ValueError("Incomplete target identities")
    seen, output = set(), {}
    for assignment in assignments:
        i, c, points = assignment["raw_id"], assignment["class_id"], assignment["points"]
        if targets[i]["raw_id"] != i or targets[i]["class_id"] != c:
            raise ValueError("Class or annotation mismatch")
        for point in points:
            if point["stride"] not in LEVELS or point["anchor"] in seen:
                raise ValueError("Wrong level or duplicate ownership")
            seen.add(point["anchor"])
        start, parts, rows = 0, [], {}
        for stride, y, x in zip(LEVELS, raw, shared, strict=True):
            selected = [p for p in points if p["stride"] == stride]
            if selected:
                part = _part(y, x, stride, start, selected, targets[i]["box"], c, gain, denominator)
                parts.append(part)
                rows[str(stride)] = _summary([part])
            else:
                rows[str(stride)] = _summary([])
            start += (1152 // stride) ** 2
        rows["all"] = _summary(parts)
        output[i] = rows
    assert all(x.grad is None for x in shared)
    return output
