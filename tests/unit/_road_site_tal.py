"""Frozen, single-view TAL probes with native IDs and isolated logit gradients."""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import _road_tal as tal


def _visible(targets, view):
    if view not in ("full", "local"):
        raise ValueError("Unknown view")
    bounds = (0, 0, 2048, 1024) if view == "full" else (410, 205, 1638, 819)
    left, top, right, bottom = bounds
    visible, ids, states = [], [], []
    for index, target in enumerate(targets):
        x, y, r, b = map(float, target["box"])
        if target["class_id"] != 8 or not (0 <= x < r <= 2048 and 0 <= y < b <= 1024):
            raise ValueError("Expected a native obstacle box")
        box = [max(x, left), max(y, top), min(r, right), min(b, bottom)]
        if box[0] >= box[2] or box[1] >= box[3]:
            states.append("outside")
            continue
        states.append("full" if box == [x, y, r, b] else "partial")
        ids.append(index)
        visible.append(dict(class_id=8, box=box))
    return bounds, visible, ids, states


def _no_gt(centers, boxes, scores):
    # Import only inside the real runner's isolated settings context.
    from ultralytics.utils.tal import TaskAlignedAssigner

    assigner = TaskAlignedAssigner(topk=10, num_classes=9, alpha=.5, beta=6., eps=tal.EPS)
    empty = scores.new_empty((1, 0, 1))
    labels, targets, soft, fg, owner = assigner(
        scores[None], boxes[None], centers, empty, boxes.new_empty((1, 0, 4)), empty.bool())
    assert (labels == 9).all() and not targets.any() and not soft.any() and not fg.any()
    assert not owner.any()  # zero is a placeholder; there is no zeroth GT


def _background(layers, roi, bounds, requests):
    centers, stride, boxes, scores = tal._decode(layers)
    _no_gt(centers, boxes, scores)
    x, y, r, b = bounds
    mask = cv2.resize(roi[y:b, x:r].astype(np.uint8), (1152, 576), interpolation=cv2.INTER_NEAREST)
    points = []
    for a, gt in requests:
        assert gt is None
        cx, cy = centers[a].tolist()
        valid = bool(mask[int(cy), int(cx)])
        p = float(scores[a, 8])
        points.append(dict(
            anchor=a, gt=None, stride=int(stride[a]), center=[cx, cy], score=p, contenders=[],
            foreground=False, owner=None, soft=0., positive=False, roi=valid, valid=valid,
            bce_grad=p if valid else 0., direction=("down" if p else "flat") if valid else "ignored",
            in_gt=None, ciou=None, metric=None, rank=None, top10=None, candidate=None, won=None,
            max_metric=None, max_ciou=None, cutoff=None,
        ))
    return dict(points=points, targets=[], swaps=[])


def _restore(result, ids, states):
    def remap(row):
        if row["gt"] is not None:
            row["gt"] = ids[row["gt"]]
            row["visibility"] = states[row["gt"]]
        else:
            row["visibility"] = None
        if "owner" in row:
            if row["owner"] is not None:
                row["owner"] = ids[row["owner"]]
            row["contenders"] = [ids[i] for i in row["contenders"]]

    for row in result["targets"] + result["points"]:
        remap(row)
    for swap in result["swaps"]:
        swap["gt"] = ids[swap["gt"]]
        for name in ("fragment", "complete", "target"):
            remap(swap[name])
            assert swap[name]["gt"] == swap["gt"]
    result["visible_ids"] = ids
    result["outside"] = [i for i, state in enumerate(states) if state == "outside"]


def _gradients(layers, result):
    # A repeated request is another observation, not an additional loss term
    # on the same leaf. Swapping the probabilities corresponds to exchanging
    # the two source logits while keeping the new assignment detached.
    points = list(result["points"])
    sources = [p["anchor"] for p in points]
    for swap in result["swaps"]:
        first, second = swap["fragment"], swap["complete"]
        points.extend((first, second))
        sources.extend((second["anchor"], first["anchor"]))
    if not points:
        return
    with torch.inference_mode(False), torch.enable_grad():
        logits = torch.cat([layer[0, 72].detach().flatten() for layer in layers])
        leaf = logits[sources].clone().requires_grad_(True)
        soft = leaf.new_tensor([p["soft"] for p in points])
        valid = leaf.new_tensor([p["roi"] for p in points], dtype=torch.bool) | (soft > 0)
        loss = F.binary_cross_entropy_with_logits(leaf, soft, reduction="none")
        grad, = torch.autograd.grad((loss * valid).sum(), leaf)
        assert grad.dtype == torch.float32 and torch.isfinite(grad).all()
        torch.testing.assert_close(leaf.detach().sigmoid(), leaf.new_tensor([p["score"] for p in points]),
                                   rtol=2e-6, atol=1e-38)
        torch.testing.assert_close(grad, leaf.new_tensor([p["bce_grad"] for p in points]),
                                   rtol=2e-6, atol=torch.finfo(torch.float32).eps)
        for point, value, allowed in zip(points, grad.tolist(), valid.tolist(), strict=True):
            assert allowed == point["valid"]
            assert point["direction"] == ("ignored" if not allowed else
                                          "down" if value > 0 else "up" if value < 0 else "flat")
            point["actual_grad"] = value


@torch.inference_mode()
def assign_sites(layers, targets, roi, view, requests, swaps):
    """Use native GT IDs in queries and outputs. Only visible GTs enter TAL."""
    if not isinstance(roi, np.ndarray) or roi.shape != (1024, 2048) or roi.dtype != np.bool_:
        raise ValueError("Expected patched boolean ROI on the native image")
    bounds, visible, ids, states = _visible(targets, view)
    local = {g: i for i, g in enumerate(ids)}

    def target_id(g):
        k = tal._index(g, len(targets))
        if k not in local:
            raise ValueError("Outside-view target cannot own a view anchor")
        return local[k]

    req = [(tal._index(a, tal.N), None if g is None else target_id(g)) for a, g in requests]
    pairs = [(tal._index(a, tal.N), tal._index(b, tal.N), target_id(g)) for a, b, g in swaps]
    if visible:
        # Retain the original all-level audits of signed CIoU, nonnegative
        # alignment, conflict ownership and per-owner soft normalization.
        result = tal.assign(layers, visible, roi, view, req, pairs)
    else:
        result = _background(layers, roi, bounds, req)
    _restore(result, ids, states)
    _gradients(layers, result)
    return result
