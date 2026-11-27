"""Per-candidate evidence for comparing locked YOLO detection entry points."""

from __future__ import annotations

import numpy as np
import torch
from torchvision.ops import nms

from car_smart_assist.config.detection import YOLO_MAX_NMS, YOLO_MAX_WH


STAGES = ("raw_geometry", "best_class", "threshold", "max_nms", "nms",
          "max_det", "native_coordinates", "roi", "one_to_one")


def candidate_steps(raw, thresholds, nms_iou, max_det, max_nms=YOLO_MAX_NMS):
    """Trace one image's [4+classes,N] pre-NMS tensor without modifying it."""
    rows = raw.transpose(0, 1)
    if rows.ndim != 2 or rows.shape[1] != 4 + len(thresholds):
        raise ValueError("Expected one [4+classes,N] raw detection head")
    if not torch.isfinite(rows).all():
        raise ValueError("Nonfinite raw detection")
    scores, labels = rows[:, 4:].max(dim=1)
    box = torch.cat((rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2), dim=1)
    passed = torch.where(scores >= raw.new_tensor(thresholds)[labels])[0]
    shortlist = passed
    if len(passed) > max_nms:
        shortlist = passed[scores[passed].argsort(descending=True)[:max_nms]]
    survivors = shortlist
    if len(shortlist):
        offset_boxes = box[shortlist] + labels[shortlist, None] * YOLO_MAX_WH
        survivors = shortlist[nms(offset_boxes, scores[shortlist], nms_iou)]
    kept = survivors[:max_det]
    detections = torch.cat((box[kept], scores[kept, None], labels[kept, None]), 1)
    return box, labels, {"threshold": passed, "max_nms": shortlist, "nms": survivors,
                         "max_det": kept}, detections


def overlaps(box, boxes):
    """IoU of one xyxy box with a possibly empty array of boxes."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    box = np.asarray(box, dtype=np.float64)
    inter = (np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])).clip(0).prod(1)
    union = (box[2:] - box[:2]).clip(0).prod() + (boxes[:, 2:] - boxes[:, :2]).clip(0).prod(1) - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def score_eligible(detections, supervised_classes, roi):
    keep = np.isin(detections[:, 5], supervised_classes)
    if roi is not None:
        centers = ((detections[:, :2] + detections[:, 2:4]) / 2).astype(int)
        x, y = centers.T
        inside = (x >= 0) & (y >= 0) & (x < roi.shape[1]) & (y < roi.shape[0])
        keep &= inside
        keep[inside] &= roi[y[inside], x[inside]]
    return keep


def match_targets(targets, detections, eligible):
    """Confidence-first matching across all GT sizes; ties retain prediction and GT order."""
    matched = {}
    for p in np.argsort(-detections[:, 4], kind="stable"):
        if not eligible[p]:
            continue
        candidates = [i for i, target in enumerate(targets)
                      if i not in matched and target["class_id"] == detections[p, 5]]
        if candidates:
            ious = overlaps(detections[p, :4], [targets[i]["box"] for i in candidates])
            pos = int(ious.argmax())
            if ious[pos] >= 0.5:
                matched[candidates[pos]] = int(p)
    return matched


def target_evidence(target, raw, boxes, labels, steps, mapped, eligible, matched_index, geometry, thresholds):
    gain_x, gain_y, left, top = geometry
    box = np.asarray(target["box"])
    canvas_gt = box * [gain_x, gain_y, gain_x, gain_y] + [left, top, left, top]
    ious = overlaps(canvas_gt, boxes)
    best = int(ious.argmax()) if len(ious) else None
    support = ious >= 0.5
    correct = labels == target["class_id"]
    counts = {"raw_geometry": int(support.sum()), "best_class": int((support & correct).sum())}
    for name, indices in steps.items():
        counts[name] = int((support[indices] & correct[indices]).sum())
    native = (overlaps(box, mapped[:, :4]) >= 0.5) & (mapped[:, 5] == target["class_id"])
    counts.update(native_coordinates=int(native.sum()), roi=int((native & eligible).sum()),
                  one_to_one=int(matched_index is not None))
    witness = None
    if best is not None:
        label = int(labels[best])
        witness = {"id": best, "iou": float(ious[best]), "scores": raw[4:, best].tolist(),
                   "best_class": label, "obstacle_is_best": label == 8,
                   "threshold_of_best_class": thresholds[label], "target_class_threshold": thresholds[target["class_id"]]}
    return {"counts": counts, "best_raw": witness,
            "matched_raw_id": None if matched_index is None else int(steps["max_det"][matched_index])}


def first_hit_difference(first, second):
    """Earliest difference in attainable hits, not the first differing float or a causal proof."""
    return next((stage for stage in STAGES if bool(first[stage]) != bool(second[stage])), None)


def compare_target(archived, routes, controlled, raw_equal, pixels_verified):
    natural = first_hit_difference(routes["validator_batch"], routes["adapter"])
    batch = first_hit_difference(routes["validator_batch"], routes["validator_single"])
    canvas = first_hit_difference(routes["validator_single"], routes["validator_common"])
    shared = first_hit_difference(routes["validator_common"], routes["adapter"])
    vhit = bool(routes["validator_batch"]["one_to_one"])
    ahit = bool(routes["adapter"]["one_to_one"])
    reproduced = archived == (True, False) and (vhit, ahit) == archived
    if not reproduced:
        conclusion = "undetermined_historical_gap_not_reproduced"
    elif not controlled or not pixels_verified:
        conclusion = "undetermined_input_control"
    elif shared:
        conclusion = "difference_persists_on_shared_canvas"
    elif batch and canvas:
        conclusion = "multiple_controlled_differences"
    elif canvas and not batch and raw_equal:
        conclusion = "canvas_change_reproduces_target_stage_difference"
    elif batch and not canvas and raw_equal:
        conclusion = "batch_change_reproduces_target_stage_difference"
    else:
        conclusion = "undetermined"
    return {"historical_pair": list(archived), "live_pair": [vhit, ahit], "reproduced": reproduced,
            "first_natural_hit_difference": natural, "batch_control_first": batch, "canvas_control_first": canvas,
            "shared_canvas_first": shared, "identical_shared_tensor": controlled,
            "identical_shared_raw": raw_equal, "native_pixels_verified": pixels_verified, "assessment": conclusion}
