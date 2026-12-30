"""Single-site interventions on a frozen nine-class obstacle branch."""

from math import isfinite
from numbers import Integral

import numpy as np
import torch


_PARTS = ("center", "piece", "rest", "mixed", "inner", "road", "other")


def _masks(zones, y, x, h, w):
    if not isinstance(zones, np.ndarray) or zones.shape != (5, 5):
        raise ValueError("Expected a 5 by 5 partition")
    if any(not isinstance(z, str) or z not in (*_PARTS, "outside") for z in zones.flat):
        raise ValueError("Unknown zone")
    yy, xx = np.arange(y - 2, y + 3)[:, None], np.arange(x - 2, x + 3)[None, :]
    valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    if not np.array_equal(zones == "outside", ~valid):
        raise ValueError("Outside labels must exactly match the canvas boundary")
    groups = {name: zones == name for name in _PARTS}
    if not groups["center"][2, 2] or groups["center"].sum() != 1:
        raise ValueError("Expected a unique center at the anchor")
    groups["edge"] = groups["piece"] | groups["rest"] | groups["mixed"]
    groups["external"] = groups["road"] | groups["other"]
    groups["neighbors"] = valid & ~groups["center"]
    return groups


@torch.inference_mode()
def intervene(branch, source, y, x, expected, zones):
    """Zero each group independently on all channels. Positive drops indicate support."""
    if any(m.training for m in branch.modules()):
        raise ValueError("Expected a frozen branch")
    if source.ndim != 4 or source.shape[0] != 1 or not source.shape[1] or source.dtype != torch.float32:
        raise ValueError("Expected one FP32 feature map")
    h, w = source.shape[-2:]
    if any(isinstance(a, bool) or not isinstance(a, Integral) for a in (y, x)) or not (0 <= y < h and 0 <= x < w):
        raise ValueError("Invalid anchor")
    y, x = int(y), int(x)
    groups = _masks(zones, y, x, h, w)

    def readout(tensor):
        logits = branch(tensor)
        if logits.shape != (1, 9, h, w) or logits.dtype != torch.float32:
            raise ValueError("Unexpected classification output")
        return logits[0, 8, y, x].clone()

    baseline = float(readout(source.clone()))
    if not isfinite(baseline) or baseline != float(expected):
        raise ValueError("Classification branch replay drifted")
    counts = {name: int(mask.sum()) for name, mask in groups.items()}
    drops = {name: 0.0 for name in groups}
    active = [name for name in groups if counts[name]]
    # Transfer only the 5x5 masks together. Every forward retains the original
    # batch, tensor shape, strides and receptive field, including at corners.
    masks = torch.as_tensor(np.stack([groups[k] for k in active]), device=source.device)
    top, left = max(0, y - 2), max(0, x - 2)
    bottom, right = min(h, y + 3), min(w, x + 3)
    ys = slice(top - y + 2, bottom - y + 2)
    xs = slice(left - x + 2, right - x + 2)
    scores = []
    for mask in masks:
        altered = source.clone()
        altered[:, :, top:bottom, left:right].masked_fill_(mask[ys, xs], 0)
        scores.append(readout(altered))
    for name, score in zip(active, torch.stack(scores).tolist(), strict=True):
        if not isfinite(score):
            raise ValueError("Nonfinite intervention output")
        drops[name] = baseline - score
    return dict(baseline=baseline, counts=counts, drops=drops)
