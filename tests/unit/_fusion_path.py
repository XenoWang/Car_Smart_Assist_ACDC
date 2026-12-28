"""Local derivatives of selected stride-16 class terms through the frozen neck."""

import math
from numbers import Integral

import torch


NODES = ("b04", "b06", "b09", "b10", "b11", "b12", "b13", "b14", "b15",
         "b16", "b17", "b18", "b19", "p16_dw1", "p16_pw1", "p16_dw2", "p16_pw2")
JOINS = {"b12": ("b11", "b06"), "b15": ("b14", "b04"), "b18": ("b17", "b13")}
ROOTS = ("b04", "b06", "b09")


def _geometry(taps, readout, y, x, channels, category):
    feature = taps["p16_pw2"]
    if not all(isinstance(i, Integral) and not isinstance(i, bool) for i in (y, x, category, *channels)):
        raise ValueError("Invalid channel or coordinate")
    if (category not in (3, 6) or len(set(channels)) != 3 or len(channels) != 3
            or min(channels) < 0 or max(channels) >= feature.shape[1]
            or not 0 <= y < feature.shape[-2] or not 0 <= x < feature.shape[-1]):
        raise ValueError("Invalid class, channel or coordinate")
    if (readout.shape != (9, feature.shape[1], 1, 1)
            or readout.device != feature.device or readout.dtype != feature.dtype):
        raise ValueError("Invalid classification readout")
    h, w = feature.shape[-2:]
    if h % 2 or w % 2:
        raise ValueError("Invalid neck geometry")
    for name in NODES:
        t = taps[name]
        shape = (h, w)
        if name in ("b04", "b14", "b15", "b16"):
            shape = (h * 2, w * 2)
        elif name in ("b09", "b10"):
            shape = (h // 2, w // 2)
        if (t.ndim != 4 or t.shape[0] != 1 or t.shape[-2:] != shape
                or t.device != feature.device or t.dtype != torch.float32 or not t.requires_grad):
            raise ValueError(f"Invalid live feature: {name}")
    if any(not taps[k].is_leaf or taps[k].grad is not None for k in ROOTS):
        raise ValueError("Expected three independent, clean leaf inputs")
    if len({taps[k].data_ptr() for k in ROOTS}) != 3:
        raise ValueError("Shared root storage")
    with torch.no_grad():
        checks = []
        for name, (a, b) in JOINS.items():
            sizes = [taps[a].shape[1], taps[b].shape[1]]
            if sum(sizes) != taps[name].shape[1]:
                raise ValueError(f"Wrong concatenation width: {name}")
            first, second = taps[name].split(sizes, dim=1)
            checks.extend(((first == taps[a]).all(), (second == taps[b]).all()))
        for low, high in (("b10", "b11"), ("b13", "b14")):
            t = taps[low]
            checks.append((taps[high].reshape(*t.shape[:3], 2, t.shape[3], 2)
                           == t[:, :, :, None, :, None]).all())
        if not torch.stack(checks).all():
            raise ValueError("Wrong concatenation order or nearest-neighbor expansion")


def _fold(g):
    # Transpose of nearest 2x replication. Summing four adjoints is not pooling.
    n, c, h, w = g.shape
    return g.reshape(n, c, h // 2, 2, w // 2, 2).sum((3, 5))


def _terms(feature, grad):
    product = feature.detach().double() * grad.double()
    return torch.stack((torch.linalg.vector_norm(grad, dtype=torch.float64), product.sum(),
                        product.clamp_min(0).sum(), product.clamp_max(0).sum()))


def _closed(total, left, right):
    # Relative to component mass, including when direct and return paths cancel.
    scale = sum(t["positive"] - t["negative"] for t in (left, right))
    error = abs(total["dot"] - left["dot"] - right["dot"])
    if error > 32 * torch.finfo(torch.float32).eps * scale + 1e-12:
        raise ValueError("Nonclosing signed branch projection")


def trace_fusion(*, branch, taps, y, x, channels, category):
    """Measure x·grad at each node for independent class-weighted scalar outputs.

    Each dot is the first derivative under a multiplicative perturbation at
    that node. Only parallel branches at the same cut may be added. In
    particular, the b13 direct path does not include the route via b14.
    """
    readout = branch[-1].weight.detach()
    channels = tuple(channels)
    _geometry(taps, readout, y, x, channels, category)
    result = []
    for channel in channels:
        weight = readout[category, channel, 0, 0]
        value = weight * taps["p16_pw2"][0, channel, y, x]
        grads = torch.autograd.grad(value, tuple(taps[k] for k in NODES), retain_graph=True)
        g = dict(zip(NODES, grads, strict=True))
        checks = []
        for name, (a, b) in JOINS.items():
            first, second = g[name].split([taps[a].shape[1], taps[b].shape[1]], dim=1)
            checks.append((first == g[a]).all())
            if b == "b13":
                direct = second
            else:
                checks.append((second == g[b]).all())
        via = _fold(g["b14"])
        # Four FP32 contributions through upsampling, then one branch sum.
        # Bound near cancellation against the sum of absolute contributions.
        eps = torch.finfo(torch.float32).eps
        for node, up, extra in (("b10", "b11", 0), ("b13", "b14", direct)):
            error = (g[node] - (_fold(g[up]) + extra)).abs()
            bound = 8 * eps * (_fold(g[up].abs()) + abs(extra))
            checks.append((error <= bound).all())
        if not torch.stack(checks).all():
            raise ValueError("Unexpected gradient route through the fusion graph")

        moments = [_terms(taps[k], g[k]) for k in NODES]
        moments.extend((_terms(taps["b13"], direct), _terms(taps["b13"], via)))
        measured = torch.stack(moments).tolist()
        if not all(math.isfinite(v) for row in measured for v in row):
            raise ValueError("Nonfinite gradient or projection")
        fields = ("grad_norm", "dot", "positive", "negative")
        rows = [dict(zip(fields, row, strict=True)) for row in measured]
        layers = dict(zip(NODES, rows[:-2], strict=True))
        splits = {name: {a: layers[a], b: rows[-2] if b == "b13" else layers[b]}
                  for name, (a, b) in JOINS.items()}
        splits["b13"] = dict(direct=rows[-2], return_path=rows[-1])
        for node, parts in splits.items():
            _closed(layers[node], *parts.values())
        observed = float(value.detach())
        if not math.isclose(layers["p16_pw2"]["dot"], observed, rel_tol=2 * eps, abs_tol=1e-12):
            raise ValueError("Readout derivative disagrees with selected contribution")
        result.append(dict(channel=int(channel), category=int(category), weight=float(weight),
                           value=observed, layers=layers, splits=splits))
    assert all(taps[k].grad is None for k in ROOTS)
    return result
