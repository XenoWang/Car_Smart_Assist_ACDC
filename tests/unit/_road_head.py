"""Pointwise diagnostics on raw logits from the frozen inference backend."""

from numbers import Integral

import numpy as np
import torch


def position(anchor):
    """Unflatten the actual three rectangular 1152-wide maps, row first."""
    if not isinstance(anchor, Integral) or isinstance(anchor, bool) or anchor < 0:
        raise ValueError("Invalid anchor")
    offset = int(anchor)
    for level, stride in enumerate((8, 16, 32)):
        h, w = 576 // stride, 1152 // stride
        if offset < h * w:
            y, x = divmod(offset, w)
            return level, stride, y, x
        offset -= h * w
    raise ValueError("Anchor outside detection head")


def readout(vector, weight, bias, logits, *, measured=None):
    """Project onto the ninth row and its actual competitor at this point."""
    v, w, b, z = [np.asarray(t, np.float64) for t in (vector, weight, bias, logits)]
    if (v.ndim != 1 or not v.size or w.shape != (9, v.size) or b.shape != (9,) or z.shape != (9,)
            or not all(np.isfinite(t).all() for t in (v, w, b, z))):
        raise ValueError("Invalid classifier evidence")
    terms = w * v if measured is None else np.asarray(measured, np.float64)
    if terms.shape != w.shape or not np.isfinite(terms).all():
        raise ValueError("Invalid impulse matrix")
    # Each measured impulse has already been rounded once with the bias added.
    eps = np.finfo(np.float32).eps
    budget = (v.size + 2) * eps * (np.abs(terms).sum(1) + np.abs(b) + 1)
    if measured is not None:
        budget += v.size * eps * np.abs(b)
        u = 2.**-11
        if (np.abs(terms - w * v) > (2*u + u*u + 3*eps)*np.abs(w*v) + 2*eps*np.abs(b[:, None])).any():
            raise ValueError("Impulse not explained by the allowed operand format")
    if (np.abs(terms.sum(1) + b - z) > budget).any():
        raise ValueError("Classifier input does not reconstruct logits")
    other = int(z[:8].argmax())
    pieces = terms[8]
    norm = float(np.linalg.norm(v))
    scale = norm * float(np.linalg.norm(w[8]))
    return dict(vector=v.tolist(), logits=z.tolist(), logit=float(z[8]), bias=float(b[8]),
                rival=other, margin=float(z[8] - z[other]), norm=norm,
                cosine=float(w[8] @ v / scale) if scale else None,
                positive=float(pieces.clip(min=0).sum()), negative=float(pieces.clip(max=0).sum()),
                contribution=pieces.tolist(), nominal=(w[8] * v).tolist(),
                margin_terms=(terms[8] - terms[other]).tolist())


@torch.inference_mode()
def impulses(layer, tensor, y, x, actual):
    """Check both FP32 arithmetic and the exact backend used by the frozen run."""
    if (layer.kernel_size != (1, 1) or layer.groups != 1 or layer.bias is None or layer.training
            or tensor.shape[0] != 1 or tensor.dtype != torch.float32 or layer.stride != (1, 1)
            or layer.padding != (0, 0) or tensor.shape[2] * tensor.shape[3] <= tensor.shape[1]):
        raise ValueError("Expected an independent affine readout per site")
    n = tensor.shape[1]
    vector = tensor[0, :, y, x]
    # Orthogonal impulses occupy independent output pixels. Keep the original
    # convolution shape, algorithm flags, and bias. A blank pixel reads the bias.
    probe = torch.zeros_like(tensor, memory_format=torch.contiguous_format)
    probe[0].flatten(1)[:, :n].copy_(torch.diag(vector))
    matrix = layer(probe)[0].flatten(1)
    assert torch.equal(matrix[:, n], layer.bias)
    products = (matrix[:, :n].double() - layer.bias[:, None].double()).cpu().numpy()
    # The separate MV reference does not use cuDNN's rounded operands.
    if tensor.is_cuda:
        assert not torch.backends.cuda.matmul.allow_tf32
    w = layer.weight[:, :, 0, 0]
    mv = torch.mv(w, vector) + layer.bias
    ref = w.double() @ vector.double() + layer.bias.double()
    mass = w.double().abs() @ vector.double().abs() + layer.bias.double().abs()
    bound = (n + 2) * torch.finfo(torch.float32).eps * (mass + 1)
    assert ((mv.double() - ref).abs() <= bound).all()
    measured = products.sum(1) + layer.bias.double().cpu().numpy()
    residual = np.abs(measured - actual.double().cpu().numpy())
    assert (residual <= bound.cpu().numpy() + n * np.finfo(np.float32).eps *
            np.abs(layer.bias.double().cpu().numpy())).all()
    return products, dict(nominal_max=float((ref-actual.double()).abs().max()),
                          strict_exceeded=bool(((ref-actual.double()).abs() > bound).any()),
                          impulse_max=float(residual.max()), mv_max=float((ref-mv.double()).abs().max()))


def edges(logits):
    """Treat each edge as a separate 16-bin distribution in units of stride."""
    t = np.asarray(logits, np.float64)
    if t.shape != (4, 16) or not np.isfinite(t).all():
        raise ValueError("Expected finite 4 by 16 regression logits")
    shifted = t - t.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    p = exp / exp.sum(axis=1, keepdims=True)
    mean = p @ np.arange(16)
    entropy = -(p * (shifted - np.log(exp.sum(axis=1, keepdims=True)))).sum(1) / np.log(16)
    ranked = np.sort(p, axis=1)
    return dict(mean=mean.tolist(), top1=ranked[:, -1].tolist(), top4=ranked[:, -4:].sum(1).tolist(),
                peak_gap=(ranked[:, -1] - ranked[:, -2]).tolist(), entropy=entropy.tolist(),
                variance=(p * (np.arange(16) - mean[:, None]) ** 2).sum(1).tolist(),
                probabilities=p.tolist())


@torch.inference_mode()
def ablate(branch, source, y, x, expected):
    """One fixed position. Remove a ring upstream of both depthwise convolutions."""
    if branch.training or source.ndim != 4 or source.shape[0] != 1:
        raise ValueError("Expected a frozen classification branch and one frame")
    h, w = source.shape[-2:]
    if not (0 <= y < h and 0 <= x < w):
        raise ValueError("Invalid center")
    yy = torch.arange(h, device=source.device).sub(y).abs()[:, None]
    xx = torch.arange(w, device=source.device).sub(x).abs()[None, :]
    radius = torch.maximum(yy, xx)
    # Keep original shape and kernel choice, including near the map boundary.
    control = branch(source.clone())[0, 8, y, x]
    if float(control) != float(expected):
        raise ValueError("Classification branch replay drifted")
    effects = {}
    for name, zone in (("center", radius == 0), ("inner", radius == 1),
                       ("outer", radius == 2), ("neighbors", (radius > 0) & (radius <= 2))):
        altered = source.masked_fill(zone[None, None], 0)
        effects[name] = float(control) - float(branch(altered)[0, 8, y, x])
    return effects


def context(semantic, center, pitch):
    if semantic.shape != (1024, 2048) or not np.isfinite(center).all() or pitch <= 0:
        raise ValueError("Bad mask, pitch or center")
    x, y = center
    if not (0 <= x < 2048 and 0 <= y < 1024):
        raise ValueError("Native point outside frame")
    # Pixel centers in the central cell, the 8 touching cells and the outer 16.
    x0, y0 = max(0, int(x - 2.5 * pitch)), max(0, int(y - 2.5 * pitch))
    x1, y1 = min(2048, int(x + 2.5 * pitch) + 1), min(1024, int(y + 2.5 * pitch) + 1)
    dx = np.arange(x0, x1)[None, :] + .5 - x
    dy = np.arange(y0, y1)[:, None] + .5 - y
    labels = semantic[y0:y1, x0:x1]
    result = dict(pixel=int(semantic[int(y), int(x)]))
    used = np.zeros_like(labels, bool)
    for key, width in zip(("center", "inner", "outer"), (.5, 1.5, 2.5), strict=True):
        r = width * pitch
        area = (dx >= -r) & (dx < r) & (dy >= -r) & (dy < r)
        sample = labels[area & ~used]
        result[key] = dict(pixels=int(sample.size), road=int((sample == 1).sum()),
                           obstacle=int((sample == 2).sum()), unknown=int((sample == 255).sum()))
        used |= area
    return result


@torch.inference_mode()
def measure(head, layers, inputs, cls, reg, anchor, view, target, semantic):
    level, stride, y, x = position(anchor)
    if view not in ("full", "local"):
        raise ValueError("Unknown view")
    gain, dx, dy = (1152 / 2048, 0, 0) if view == "full" else (1152 / 1228, 410, 205)
    cbranch, rbranch = head.cv3[level], head.cv2[level]
    assert not head.training and head.stride[level].item() == stride
    assert len(cbranch) == 3 and all(cbranch[i][0].conv.kernel_size == (3, 3)
                                     and cbranch[i][1].conv.kernel_size == (1, 1) for i in (0, 1))
    raw = layers[level]
    assert raw.shape == (1, 73, 576 // stride, 1152 // stride)
    assert all(t.shape == (1, 64, *raw.shape[2:]) for t in (cls[level], reg[level]))
    assert all(t.dtype == torch.float32 for t in (inputs[level], cls[level], reg[level], raw))
    point = raw[0, :, y, x]
    assert torch.isfinite(point).all()

    def cpu(t):
        return t.detach().double().cpu().numpy()

    w = cpu(cbranch[-1].weight[:, :, 0, 0])
    v = cpu(cls[level][0, :, y, x])
    terms, cls_check = impulses(cbranch[-1], cls[level], y, x, point[64:])
    values = readout(v, w, cpu(cbranch[-1].bias), cpu(point[64:]), measured=terms)
    _, reg_check = impulses(rbranch[-1], reg[level], y, x, point[:64])
    reg_v = cpu(reg[level][0, :, y, x])
    dist = cpu(point[:64])
    distribution = edges(dist.reshape(4, 16))
    pitch = stride / gain
    center = np.array([dx + (x + .5) * pitch, dy + (y + .5) * pitch])
    box = np.tile(center, 2) + np.array([-1, -1, 1, 1]) * pitch * distribution["mean"]
    box = np.clip(box, [dx, dy] * 2, [2048 - dx, 1024 - dy] * 2)
    cx = side_error = None
    if target is not None:
        gt = np.asarray(target["box"], np.float64)
        size = gt[2:] - gt[:2]
        assert (size > 0).all() and target["class_id"] == 8
        cx = ((center - gt[:2]) / size).tolist()
        side_error = ((box - gt) / np.tile(size, 2)).tolist()
    patch = raw[0, 72, max(y - 1, 0):y + 2, max(x - 1, 0):x + 2]
    neighbors = cpu(patch).copy()
    local_i = (min(1, y), min(1, x))
    neighbors[local_i] = np.nan
    effects = ablate(cbranch, inputs[level], y, x, point[72])
    return dict(**values, stride=stride, anchor=int(anchor), score=float(point[72].sigmoid()),
                box=box.tolist(), center=center.tolist(), gt_relative=cx, edge_error=side_error,
                reg_vector=reg_v.tolist(), dfl=distribution, context=context(semantic, center, pitch),
                neighbor_logit=float(np.nanmean(neighbors)), neighbor_max=float(np.nanmax(neighbors)),
                occlusion=effects, cls_check=cls_check, reg_check=reg_check)
