"""Frozen classifier readout, using actual inputs to the last 1x1 convolution."""

import math

import numpy as np
import torch


def decompose(vector, weights, bias, logits, category):
    """Keep norm, projection and bias distinct. A zero vector has no direction."""
    f, w, b, z = (np.asarray(x, dtype=np.float64) for x in (vector, weights, bias, logits))
    if (f.ndim != 1 or not f.size or w.shape != (9, f.size)
            or b.shape != (9,) or z.shape != (9,) or category not in (3, 6)):
        raise ValueError("Invalid classifier dimensions or target")
    if not all(np.isfinite(x).all() for x in (f, w, b, z)):
        raise ValueError("Nonfinite classifier observation")
    projection = w @ f
    # Componentwise bound for the single-precision dot product with a bias.
    # Includes summation in a different order, even under near cancellation.
    budget = (f.size + 2) * np.finfo(np.float32).eps * (np.abs(w) @ np.abs(f) + abs(b) + 1)
    if (abs(projection + b - z) > budget).any():
        raise ValueError("Readout does not reconstruct the observed logits")
    norm = float(np.linalg.norm(f))
    weight = float(np.linalg.norm(w[category]))
    denominator = norm * weight
    rival = int(np.argmax(np.where(np.arange(9) == category, -np.inf, z)))
    value = float(z[category])
    return dict(
        vector=f.tolist(), logits=z.tolist(), norm=norm, rms=norm / math.sqrt(f.size),
        weight_norm=weight, cosine=float(projection[category] / denominator) if denominator else None,
        projection=float(projection[category]), bias=float(b[category]), logit=value,
        score=math.exp(-float(np.logaddexp(0.0, -value))),
        winner=int(z.argmax()), rival=rival, margin=value - float(z[rival]),
        margin_projection=float(projection[category] - projection[rival]),
        margin_bias=float(b[category] - b[rival]),
    )


def _positions(box, boxes, xy):
    """Locate best IoU and center references independently of classification."""
    lower = np.maximum(box[:2], boxes[:, :2])
    upper = np.minimum(box[2:], boxes[:, 2:])
    inter = np.maximum(0, upper - lower).prod(1)
    union = (box[2:] - box[:2]).prod() + (boxes[:, 2:] - boxes[:, :2]).prod(1) - inter
    iou = inter / union
    distance_sq = np.square(xy - (box[:2] + box[2:]) / 2).sum(1)
    return iou, distance_sq


@torch.no_grad()
def extract(*, maps, raw, head, targets, spatial, boxes, xy):
    """One observation per GT, level and selector. Anchor IDs use the full pyramid."""
    boxes = np.asarray(boxes, dtype=np.float64)
    xy = np.asarray(xy, dtype=np.float64)
    if len(maps) != 3 or len(raw) != 3 or boxes.shape != (27216, 4) or xy.shape != (27216, 2):
        raise ValueError("Expected aligned 1152-pixel pyramid")
    result = {rid: {} for rid in spatial}
    start = 0
    for stride, feature, layer, branch in zip((8, 16, 32), maps, raw, head.cv3, strict=True):
        side = 1152 // stride
        conv = branch[-1]
        assert conv.kernel_size == (1, 1) and conv.groups == 1 and conv.bias is not None
        assert feature.shape == (1, conv.in_channels, side, side)
        assert layer.shape == (1, 73, side, side) and feature.dtype == layer.dtype == torch.float32
        stop = start + side * side
        requests = {rid: data["levels"][str(stride)] for rid, data in spatial.items()}
        ids = sorted({index for slots in requests.values() for index in slots.values() if index is not None})
        if not ids or ids[0] < start or ids[-1] >= stop:
            raise ValueError("Anchor is on the wrong layer")
        # Copy only sampled rows, not a full activation map per target.
        local = torch.tensor(ids, device=feature.device, dtype=torch.long) - start
        vectors = feature[0].flatten(1).T[local].cpu().numpy()
        logits = layer[0, 64:].flatten(1).T[local].cpu().numpy()
        weights = conv.weight.detach()[:, :, 0, 0].cpu().numpy()
        bias = conv.bias.detach().cpu().numpy()
        index = {anchor: i for i, anchor in enumerate(ids)}
        for rid, slots in requests.items():
            target = targets[rid]
            assert target["raw_id"] == rid and set(slots) == {"center", "best", "local"}
            gt = np.asarray(target["box"], dtype=np.float64)
            iou, d2 = _positions(gt, boxes[start:stop], xy[start:stop])
            assert slots["best"] is not None and slots["center"] is not None
            assert iou[slots["best"] - start] == iou.max()
            assert math.isclose(d2[slots["center"] - start], float(d2.min()), abs_tol=1e-9)
            measurements = {}
            for key, anchor in slots.items():
                if anchor is None:
                    measurements[key] = None
                    continue
                j = index[anchor]
                readout = decompose(vectors[j], weights, bias, logits[j], target["class_id"])
                quality = float(iou[anchor - start])
                if key == "local":
                    assert quality >= 0.3
                measurements[key] = dict(anchor=int(anchor), xy=xy[anchor].tolist(),
                                         iou=quality, box=boxes[anchor].tolist(), **readout)
            result[rid][str(stride)] = measurements
        start = stop
    return result
