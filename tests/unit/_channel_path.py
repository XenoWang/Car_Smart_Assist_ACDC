"""Read out a frozen YOLO11 stride-16 classification path at one grid site.

With the observed sigmoid gates fixed, each unit is affine. Propagate the
classifier coefficient backwards through those affine maps. This is an
additive identity, not a SiLU derivative or a prediction for a new input.
"""

import numpy as np
import torch
from torch import nn


def _array(tensor):
    value = tensor.detach().to(device="cpu", dtype=torch.float64, copy=True).numpy()
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite path data")
    return value


def _transpose(coeff, kernel, depthwise):
    if not depthwise:
        return np.einsum("mohw,oi->mihw", coeff, kernel[:, :, 0, 0])
    # PyTorch Conv2d is cross-correlation. Scatter each coefficient to the
    # original sampling sites without flipping the kernel a second time.
    n, c, h, w = coeff.shape
    padded = np.zeros((n, c, h + 2, w + 2))
    for dy in range(3):
        for dx in range(3):
            padded[:, :, dy:dy + h, dx:dx + w] += coeff * kernel[:, 0, dy, dx][None, :, None, None]
    return padded[:, :, 1:-1, 1:-1]


def _parameters(unit, depthwise):
    conv, bn = unit.conv, unit.bn
    side = 3 if depthwise else 1
    if (conv.kernel_size != (side, side) or conv.padding != (side // 2,) * 2
            or conv.padding_mode != "zeros" or conv.bias is not None
            or conv.stride != (1, 1) or conv.dilation != (1, 1)
            or conv.groups != (conv.in_channels if depthwise else 1)
            or (depthwise and conv.out_channels != conv.in_channels)
            or not isinstance(unit.act, nn.SiLU)):
        raise ValueError("Unsupported branch geometry or activation")
    if (not isinstance(bn, nn.BatchNorm2d) or bn.num_features != conv.out_channels
            or bn.training or not bn.track_running_stats or not bn.affine):
        raise ValueError("Expected frozen affine batch normalization")
    variance = _array(bn.running_var)
    if (variance < 0).any() or not np.isfinite(bn.eps) or bn.eps <= 0:
        raise ValueError("Invalid normalization scale")
    gain = _array(bn.weight) / np.sqrt(variance + bn.eps)
    offset = _array(bn.bias) - gain * _array(bn.running_mean)
    return _array(conv.weight), gain[:, None, None], offset[:, None, None]


def _sum(x):
    return x.sum(axis=(1, 2, 3))


@torch.no_grad()
def decompose(*, branch, taps, y, x, channels, category):
    """Return one signed trace per requested channel, in the caller's order."""
    ids = list(channels)
    if (not ids or not all(type(i) in (int, np.int32, np.int64) for i in [y, x, *ids])
            or not (0 <= y < 72 and 0 <= x < 72) or len(set(ids)) != len(ids)
            or category not in (3, 6)):
        raise ValueError("Invalid site, target or channel selection")
    classifier = branch[2]
    if (classifier.kernel_size != (1, 1) or classifier.groups != 1
            or classifier.out_channels != 9 or min(ids) < 0 or max(ids) >= classifier.in_channels):
        raise ValueError("Invalid classifier or channel index")
    top, bottom = max(0, y - 2), min(72, y + 3)
    left, right = max(0, x - 2), min(72, x + 3)
    cy, cx = y - top, x - left

    def patch(key, width):
        tensor = taps[key]
        if tensor.shape != (1, width, 72, 72) or tensor.dtype != torch.float32:
            raise ValueError(f"Invalid tap: {key}")
        return _array(tensor[0, :, top:bottom, left:right])

    weights = _array(classifier.weight[category, :, 0, 0])[ids]
    coeff = np.zeros((len(ids), classifier.in_channels, bottom - top, right - left))
    coeff[np.arange(len(ids)), ids, cy, cx] = weights
    rows = [dict(channel=int(i), weight=float(w), blocks={}) for i, w in zip(ids, weights, strict=True)]
    offsets = np.zeros(len(ids))
    budget = np.zeros(len(ids))
    # All tape values and layer parameters were rounded in FP32. Bound the
    # absolute summation error using *unsigned* path terms, not the signed sum.
    eps = np.finfo(np.float32).eps
    names = ("dw1", "pw1", "dw2", "pw2")
    for index in reversed(range(4)):
        key = names[index]
        unit = branch[index // 2][index % 2]
        depthwise = index % 2 == 0
        kernel, gain, bias = _parameters(unit, depthwise)
        width = unit.conv.out_channels
        if coeff.shape[1] != width:
            raise ValueError("Discontinuous branch channel dimensions")
        prev = patch("p16_" + names[index - 1] if index else "b19", unit.conv.in_channels)
        conv, bn, act = [patch("p16_" + key + suffix, width) for suffix in ("_conv", "_bn", "")]
        gate = np.exp(-np.logaddexp(0.0, -bn))
        if (abs(gain * conv + bias - bn) > 16 * eps * (1 + abs(gain * conv) + abs(bias))).any():
            raise ValueError(f"Batch normalization does not match the observed tap: {key}")
        if (abs(gate * bn - act) > 8 * eps * (1 + abs(act))).any():
            raise ValueError(f"SiLU does not match the observed tap: {key}")
        factor = coeff * gate
        new = _transpose(factor * gain, kernel, depthwise)
        contributions = new * prev
        pos = _sum(np.maximum(contributions, 0))
        neg = _sum(np.minimum(contributions, 0))
        offset = _sum(factor * bias)
        output = _sum(coeff * act)
        before = _sum(coeff * bn)
        residual = output - offset - pos - neg
        fan_in = kernel.shape[1] * kernel.shape[2] * kernel.shape[3]
        magnitude = _sum(_transpose(abs(factor * gain), abs(kernel), depthwise) * abs(prev))
        bound = eps * ((fan_in + 4) * magnitude + 32 * _sum(abs(coeff) * (1 + abs(bn) + abs(bias))))
        if (abs(residual) > bound).any():
            raise ValueError(f"Signed reconstruction did not close: {key}")
        budget += bound
        offsets += offset
        for i, row in enumerate(rows):
            row["blocks"][key] = dict(
                output=float(output[i]), bn=float(before[i]), input=float(pos[i] + neg[i]),
                positive=float(pos[i]), negative=float(neg[i]), offset=float(offset[i]),
                residual=float(residual[i]),
            )
            if key == "pw2":
                j = ids[i]
                inputs = kernel[j, :, 0, 0] * prev[:, cy, cx]
                if abs(inputs.sum() - conv[j, cy, cx]) > (fan_in + 2) * eps * abs(inputs).sum():
                    raise ValueError("Last pointwise kernel does not reproduce its output")
                row.update(
                    conv=float(conv[j, cy, cx]), bn=float(bn[j, cy, cx]),
                    act=float(act[j, cy, cx]), gate=float(gate[j, cy, cx]),
                    gain=float(gain[j, 0, 0]), offset=float(bias[j, 0, 0]),
                    projection=float(output[i]), pw2_inputs=inputs.tolist(),
                    pw2_terms=contributions[i, :, cy, cx].tolist(),
                )
        coeff = new

    # The two 3x3 convolutions see at most a 5x5 input. Pad only the
    # contribution display at image edges, never invent BN outputs off-frame.
    for i, row in enumerate(rows):
        spatial = np.zeros((5, 5))
        spatial[2 - cy:2 + bottom - y, 2 - cx:2 + right - x] = contributions[i].sum(axis=0)
        total = float(spatial.sum())
        inner = float(spatial[1:4, 1:4].sum())
        row["b19"] = dict(
            total=total, center=float(spatial[2, 2]), inner=float(inner - spatial[2, 2]),
            outer=float(total - inner), channels=contributions[i].sum((1, 2)).tolist(),
            spatial=spatial.tolist(),
        )
        row["offset_total"] = float(offsets[i])
        row["residual"] = float(row["projection"] - total - offsets[i])
        if abs(row["residual"]) > budget[i]:
            raise ValueError("Input plus offsets does not reproduce selected channel")
    return rows
