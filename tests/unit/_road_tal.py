"""Counterfactual TAL on frozen L&F views, never a replay of historical batches."""

from numbers import Integral
from unittest.mock import patch

import cv2
import numpy as np
import torch


STRIDES = (8, 16, 32)
N = 13608
EPS = 1e-9


def _project(targets, roi, view):
    if view not in ("full", "local") or not targets:
        raise ValueError("Expected an annotated full or local view")
    if roi.shape != (1024, 2048) or roi.dtype != np.bool_:
        raise ValueError("Expected the patched native boolean ROI")
    x, y, r, b = (0, 0, 2048, 1024) if view == "full" else (410, 205, 1638, 819)
    gt = np.array([t["box"] for t in targets], dtype=np.float64)
    if (any(t["class_id"] != 8 for t in targets) or gt.shape != (len(targets), 4)
            or not np.isfinite(gt).all() or (gt[:, :2] < [x, y]).any()
            or (gt[:, 2:] > [r, b]).any() or (gt[:, :2] >= gt[:, 2:]).any()):
        raise ValueError("Expected complete, nonempty obstacle boxes in this view")
    mask = cv2.resize(roi[y:b, x:r].astype(np.uint8), (1152, 576), interpolation=cv2.INTER_NEAREST)
    return (gt - [x, y, x, y]) * (1152 / (r - x)), mask.astype(bool)


def _decode(layers):
    if len(layers) != 3 or any(
        t.shape != (1, 73, 576 // s, 1152 // s) or t.dtype != torch.float32
        or t.device != layers[0].device or not torch.isfinite(t).all()
        for t, s in zip(layers, STRIDES, strict=True)
    ):
        raise ValueError("Expected three finite FP32 576x1152 view maps")
    device = layers[0].device
    levels = []
    for s in STRIDES:
        y, x = torch.meshgrid(torch.arange(576 // s, device=device),
                              torch.arange(1152 // s, device=device), indexing="ij")
        levels.append(torch.stack((x.flatten(), y.flatten()), 1).float() + .5)
    anchors = torch.cat(levels)
    stride = torch.cat([a.new_full((len(a), 1), s) for a, s in zip(levels, STRIDES, strict=True)])
    raw = torch.cat([t.view(1, 73, -1) for t in layers], 2)
    dist, logits = [x.transpose(1, 2).contiguous() for x in raw.split((64, 9), dim=1)]
    bins = torch.arange(16, dtype=torch.float32, device=device)
    edges = dist.view(1, N, 4, 16).softmax(3).matmul(bins)[0]
    boxes = torch.cat((anchors - edges[:, :2], anchors + edges[:, 2:]), dim=1) * stride
    return anchors * stride, stride[:, 0], boxes, logits[0].sigmoid()


def _audit(inside, top, pre, metric, quality, foreground, owner, soft):
    # No tie-breaking on index here. The real top-k routine decides exact ties,
    # including zero alignments; independently check the cut against all levels.
    assert torch.equal(pre, inside & top)
    assert (top.sum(1) == 10).all()
    cutoff = metric.masked_fill(~top, torch.inf).amin(1)
    assert (metric.masked_fill(top, -1).amax(1) <= cutoff).all()
    n = pre.sum(0)
    assert torch.equal(foreground, n > 0)
    win = torch.where(n > 1, quality.argmax(0), pre.long().argmax(0))
    assert torch.equal(owner[foreground], win[foreground])
    owned = foreground[None] & (owner[None] == torch.arange(len(pre), device=pre.device)[:, None])
    peak_m = (metric * owned).amax(1)
    peak_q = (quality * owned).amax(1)
    assert torch.isfinite(soft).all() and ((soft >= 0) & (soft <= 1)).all()
    assert not soft[~foreground].any()
    k = owner[foreground]
    a = torch.where(foreground)[0]
    expected = metric[k, a].double() * peak_q[k].double() / (peak_m[k].double() + EPS)
    torch.testing.assert_close(soft[foreground].double(), expected, rtol=1e-6, atol=2e-36)
    return owned, peak_m, peak_q, cutoff


def _measure(assigner, centers, stride, decoded, scores, gt, ciou, mask, requests):
    count = len(gt)
    labels = gt.new_full((1, count, 1), 8)
    valid = torch.ones_like(labels, dtype=torch.bool)
    trace = {}
    original_top = assigner.select_topk_candidates
    original_pos = assigner.get_pos_mask

    def top_mask(*args, **kwargs):
        result = original_top(*args, **kwargs)
        trace["top"] = result[0].bool().clone()
        return result

    def candidates(*args, **kwargs):
        pos, metric, quality = original_pos(*args, **kwargs)
        # The assigner updates positive masks and metrics in place.
        trace.update(pre=pos[0].bool().clone(), metric=metric[0].clone(), quality=quality[0].clone())
        return pos, metric, quality

    with patch.object(assigner, "get_pos_mask", candidates), patch.object(
        assigner, "select_topk_candidates", top_mask
    ):
        classes, assigned, soft, fg, owner = assigner(
            scores[None], decoded[None], centers, labels, gt[None], valid)
    assert soft.device == scores.device and not soft[:, :, :8].any()
    soft, fg, owner = soft[0, :, 8], fg[0], owner[0]
    assert (classes[0, fg] == 8).all() and torch.equal(assigned[0, fg], gt[owner[fg]])
    inside = (((centers - gt[:, None, :2]) > EPS) & ((gt[:, None, 2:] - centers) > EPS)).all(2)
    quality = trace["quality"]
    torch.testing.assert_close(quality, ciou.clamp(min=0) * inside, rtol=2e-6, atol=1e-6)
    metric = trace["metric"]
    predicted = scores[:, 8].double().sqrt() * quality.double().pow(6)
    torch.testing.assert_close(metric.double(), predicted, rtol=2e-6, atol=2e-37)
    owned, peak_m, peak_q, cutoff = _audit(
        inside, trace["top"], trace["pre"], metric, quality, fg, owner, soft)
    summary = []
    for g in range(count):
        ids = torch.where(owned[g])[0]
        positive = ids[soft[ids] > 0]
        summary.append(dict(gt=g, centers=int(inside[g].sum()), candidates=int(trace["pre"][g].sum()),
                            foreground=len(ids), positives=len(positive), positive_ids=positive.tolist(),
                            best=int(positive[soft[positive].argmax()]) if len(positive) else None,
                            max_metric=float(peak_m[g]), max_ciou=float(peak_q[g]),
                            cutoff=float(cutoff[g]), total_soft=float(soft[ids].sum())))
    points = []
    for a, g in requests:
        winners = torch.where(trace["pre"][:, a])[0].tolist()
        link = int(owner[a]) if fg[a] else None
        p, y = float(scores[a, 8]), float(soft[a])
        supervised = bool(mask[a]) or y > 0
        # Derivative w.r.t. the logit before positive weighting and normalization.
        grad = p - y if supervised else 0.
        point = dict(anchor=a, gt=g, stride=int(stride[a]), center=centers[a].tolist(),
                     score=p, contenders=winners, foreground=link is not None, owner=link,
                     soft=y, positive=y > 0, roi=bool(mask[a]), valid=supervised, bce_grad=grad,
                     direction="ignored" if not supervised else
                     "down" if grad > 0 else "up" if grad < 0 else "flat")
        for key in ("in_gt", "ciou", "metric", "rank", "top10", "candidate", "won",
                    "max_metric", "max_ciou", "cutoff"):
            point[key] = None
        if g is not None:
            value = float(metric[g, a])
            point.update(in_gt=bool(inside[g, a]), ciou=float(ciou[g, a]), metric=value,
                         rank=1 + int((metric[g] > value).sum()) if value > 0 else None,
                         top10=bool(trace["top"][g, a]), candidate=g in winners, won=link == g,
                         max_metric=summary[g]["max_metric"], max_ciou=summary[g]["max_ciou"],
                         cutoff=summary[g]["cutoff"])
        points.append(point)
    return dict(points=points, targets=summary)


def _index(i, size):
    if not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < size:
        raise ValueError("Invalid anchor or target index")
    return int(i)


def _exchange(scores, a, b):
    if a == b:
        raise ValueError("Cannot exchange a candidate with itself")
    changed = scores.clone()
    changed[a, 8], changed[b, 8] = scores[b, 8], scores[a, 8]
    return changed


@torch.inference_mode()
def assign(layers, targets, roi, view, requests, swaps):
    """Controlled assignment only. GT does not select boxes for inference."""
    mapped, valid = _project(targets, roi, view)
    requests = [(_index(a, N), _index(g, len(targets)) if g is not None else None)
                for a, g in requests]
    swaps = [(_index(a, N), _index(b, N), _index(g, len(targets))) for a, b, g in swaps]
    centers, stride, decoded, scores = _decode(layers)
    from ultralytics.utils.metrics import bbox_iou
    from ultralytics.utils.tal import TaskAlignedAssigner

    gt = torch.as_tensor(mapped, dtype=torch.float32, device=scores.device)
    ciou = bbox_iou(gt[:, None], decoded[None], xywh=False, CIoU=True).squeeze(-1)
    x, y = centers.long().T
    mask = torch.as_tensor(valid, device=scores.device)[y, x]
    assigner = TaskAlignedAssigner(topk=10, num_classes=9, alpha=.5, beta=6., eps=EPS)

    def measure(probabilities, query):
        return _measure(assigner, centers, stride, decoded, probabilities, gt, ciou, mask, query)

    baseline = measure(scores, requests)
    baseline["swaps"] = []
    for a, b, g in swaps:
        changed = measure(_exchange(scores, a, b), [(a, g), (b, g)])
        first, second = changed["points"]
        assert first["score"] == float(scores[b, 8]) and second["score"] == float(scores[a, 8])
        baseline["swaps"].append(dict(gt=g, fragment=first, complete=second,
                                      target=changed["targets"][g]))
    return baseline
