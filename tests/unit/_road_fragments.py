"""Frozen post-E obstacle comparisons in original image coordinates."""

import numpy as np

from _road_views import fuse, window


ARMS = tuple("ENGL")


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _intersection(a, b):
    width = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def _support_rows(width, height, base, local):
    # Opposite-view evidence may have been discarded by E's cross-view NMS.
    # Translate once, with the same FP32 native mapping used by E.
    x, y, r, b = window(width, height)
    translated = local.copy()
    translated[:, :4] += np.array([x, y, x, y], np.float32)
    result = {"base": [], "local": []}
    for name, view in (("base", base), ("local", translated)):
        for i, row in enumerate(view.tolist()):
            if row[5] != 8 or _area(row) <= 0:
                continue
            if name == "local" and (row[0] <= x or row[1] <= y or row[2] >= r or row[3] >= b):
                continue
            result[name].append(([name, i], row))
    return result


def _support(small, candidates, parent_origin):
    area = _area(small)
    found = []
    for origin, box in candidates:
        other = _area(box)
        if origin == parent_origin or not area / 2 <= other <= 2 * area:
            continue
        intersect = _intersection(small, box)
        iou = intersect / (area + other - intersect)
        if iou >= .5:
            found.append(dict(origin=origin, iou=iou, ratio=other / area))
    return found


def suppress(arm, width, height, base, local):
    """Filter E rows without using labels, changing scores or reordering outputs.

    Cover and parent indices refer to E. Support origins instead refer to the
    original two views, including corroboration already deduplicated by E.
    """
    if arm not in ARMS:
        raise ValueError("Unknown fragment comparison")
    boxes, merged = fuse("E", width, height, base=base, local=local)
    origins = merged["origins"]
    rows = boxes.tolist()
    ids = [i for i, row in enumerate(rows) if row[5] == 8]
    areas = {i: _area(rows[i]) for i in ids}
    order = sorted(ids, key=lambda i: (-areas[i], i))
    views = _support_rows(width, height, base, local) if arm in ("G", "L") and len(ids) > 1 else None
    retained, events = [], {}
    for i in order:
        small = rows[i]
        source = origins[i][0]
        covers, support = [], []
        parent = None
        if arm != "E" and areas[i] > 0:
            cx, cy = (small[0] + small[2]) / 2, (small[1] + small[3]) / 2
            for j in retained:
                x, y, r, b = rows[j][:4]
                if areas[j] > areas[i] and x <= cx < r and y <= cy < b:
                    intersection = _intersection(small, rows[j])
                    if 2 * intersection >= areas[i]:
                        covers.append(dict(e_index=j, coverage=intersection / areas[i],
                                           ratio=areas[i] / areas[j]))
        if arm == "E":
            status = "baseline"
        elif not areas[i]:
            status = "degenerate"
        elif not covers:
            status = "no_cover"
        elif arm == "N":
            status, parent = "removed", covers[0]["e_index"]
        elif len(covers) != 1:
            status = "ambiguous"
        else:
            j = covers[0]["e_index"]
            opposite = "local" if source == "base" else "base"
            support = _support(small, views[opposite], origins[j])
            if 2 * areas[i] > areas[j]:
                status = "large_ratio"
            elif rows[j][4] < small[4]:
                status = "stronger"
            elif support:
                status = "support"
            elif arm == "L" and (source != "local" or origins[j][0] != "base"):
                status = "scope"
            else:
                status, parent = "removed", j
        if parent is None and areas[i] > 0:
            retained.append(i)
        events[i] = dict(e_index=i, origin=origins[i], status=status, parent=parent,
                         covers=covers, support=support)

    kept = [i for i in range(len(rows)) if i not in events or events[i]["parent"] is None]
    return boxes[kept], dict(kept=kept, origins=[origins[i] for i in kept],
                             events=[events[i] for i in ids])
