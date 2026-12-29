"""Post-inference, single-view comparisons on native obstacle annotations."""

import numpy as np


LEVELS = (8, 16, 32)


def _truth(targets, shape):
    h, w = shape
    gt = np.asarray([t["box"] for t in targets], dtype=np.float64).reshape(len(targets), 4)
    if (any(t["class_id"] != 8 for t in targets) or not np.isfinite(gt).all()
            or (gt[:, :2] < 0).any() or (gt[:, 2:] > (w, h)).any()
            or (gt[:, :2] >= gt[:, 2:]).any()):
        raise ValueError("Expected native obstacle labels")
    return gt


def instance_map(semantic, instances, targets):
    """Use foreground pixels only. An instance code is not a target index."""
    if (semantic.ndim != 2 or semantic.shape != instances.shape
            or not np.issubdtype(instances.dtype, np.integer)):
        raise ValueError("Invalid semantic and instance maps")
    gt = _truth(targets, semantic.shape)
    owners = np.full(semantic.shape, -1, dtype=np.int32)
    y, x = np.nonzero(semantic == 2)
    codes = instances[y, x]
    seen = set()
    for code in np.unique(codes):
        if code < 1000:
            raise ValueError("Foreground pixel without an instance")
        keep = codes == code
        xx, yy = x[keep], y[keep]
        box = [xx.min(), yy.min(), xx.max() + 1, yy.max() + 1]
        hits = np.flatnonzero(np.isclose(gt, box, atol=1e-6, rtol=0).all(1))
        if len(hits) != 1 or int(hits[0]) in seen:
            raise ValueError("Unmatched or ambiguous instance extent")
        i = int(hits[0])
        seen.add(i)
        owners[yy, xx] = i
    if len(seen) != len(targets):
        raise ValueError("Missing instance for a native label")
    return owners


def _patch(values, box):
    # Include pixel center i + .5 on the lower edge and exclude the upper edge.
    x, y, r, b = np.ceil(box - .5).astype(np.intp)
    return values[y:b, x:r]


def _only_owner(owners, box):
    pixels = _patch(owners, box)
    ids = pixels[pixels >= 0]
    if not ids.size or ids.min() != ids.max():
        return None
    return int(ids[0])


def _overlap(gt, boxes):
    size = np.minimum(boxes[:, 2:], gt[2:]) - np.maximum(boxes[:, :2], gt[:2])
    inter = np.maximum(0, size).prod(1)
    gt_area = (gt[2:] - gt[:2]).prod()
    area = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    return inter, inter / (gt_area + area - inter), gt_area, area


def _fragment(inter, iou, gt_area, area):
    return (area > 0) & (iou < .5) & (area * 2 <= gt_area) & (inter * 2 >= area)


def _best(ids, values):
    # ids is in original head order. The first anchor wins an exact tie.
    return int(ids[values[ids].argmax()]) if len(ids) else None


def select(boxes, scores, winners, strides, targets, semantic, owners, bounds):
    """Select independently in each view before any threshold or inversion check."""
    boxes, scores, winners, strides = map(np.asarray, (boxes, scores, winners, strides))
    boxes = boxes.astype(np.float64, copy=False)
    if (semantic.ndim != 2 or owners.shape != semantic.shape or boxes.ndim != 2 or boxes.shape[1] != 4
            or any(v.shape != (len(boxes),) for v in (scores, winners, strides))
            or not np.isfinite(boxes).all() or not np.isfinite(scores).all()
            or (scores < 0).any() or (scores > 1).any()
            or not np.isin(winners, np.arange(9)).all() or not np.isin(strides, LEVELS).all()):
        raise ValueError("Misaligned native candidates")
    h, w = semantic.shape
    x, y, r, b = bounds
    if not (0 <= x < r <= w and 0 <= y < b <= h):
        raise ValueError("Invalid view bounds")
    if ((boxes[:, :2] < (x, y)).any() or (boxes[:, 2:] > (r, b)).any()
            or (boxes[:, :2] > boxes[:, 2:]).any()):
        raise ValueError("Candidates must already be clipped and mapped to native coordinates")
    eligible = winners == 8
    if tuple(bounds) != (0, 0, w, h):
        eligible &= (boxes[:, :2] > (x, y)).all(1) & (boxes[:, 2:] < (r, b)).all(1)
    result = []
    for i, gt in enumerate(_truth(targets, semantic.shape)):
        if gt[2] <= x or gt[3] <= y or gt[0] >= r or gt[1] >= b:
            visibility = "outside"
        elif gt[0] >= x and gt[1] >= y and gt[2] <= r and gt[3] <= b:
            visibility = "full"
        else:
            visibility = "partial"
        complete = pieces = np.empty(0, dtype=np.intp)
        iou = np.empty(0)
        if visibility == "full":
            inter, iou, gt_area, area = _overlap(gt, boxes)
            complete = np.flatnonzero(eligible & (iou >= .5))
            potential = np.flatnonzero(eligible & _fragment(inter, iou, gt_area, area))
            pieces = np.asarray([j for j in potential if _only_owner(owners, boxes[j]) == i], dtype=np.intp)
        levels = {
            str(s): dict(complete=_best(complete[strides[complete] == s], scores),
                         fragment=_best(pieces[strides[pieces] == s], scores))
            for s in LEVELS
        }
        result.append(dict(gt=i, visibility=visibility, levels=levels,
                           complete=_best(complete, scores), fragment=_best(pieces, scores),
                           complete_count=len(complete), fragment_count=len(pieces),
                           geom_complete=_best(complete, iou), geom_fragment=_best(pieces, iou)))
    return result


def classify(box, targets, semantic, owners):
    """Categorize an eligible, unmatched, nonduplicate detection after fusion."""
    d = np.asarray(box, dtype=np.float64)
    if (semantic.ndim != 2 or semantic.shape != owners.shape or d.shape not in ((4,), (6,))
            or not np.isfinite(d).all() or (len(d) == 6 and d[5] != 8)):
        raise ValueError("Expected a scored obstacle in native coordinates")
    d = d[:4]
    if (d[:2] < 0).any() or (d[2:] > semantic.shape[::-1]).any() or (d[:2] > d[2:]).any():
        raise ValueError("Invalid obstacle coordinates")
    gt = _truth(targets, semantic.shape)
    owner = _only_owner(owners, d)
    if owner is not None:
        if owner >= len(gt):
            raise ValueError("Unknown target in ownership map")
        if _fragment(*_overlap(gt[owner], d[None]))[0]:
            return "fragment", owner
    sample = _patch(semantic, d)
    if sample.size and (sample == 1).all():
        shared = np.minimum(d[2:], gt[:, 2:]) - np.maximum(d[:2], gt[:, :2])
        if not (shared > 0).all(1).any():
            return "road", None
    return "other", None
