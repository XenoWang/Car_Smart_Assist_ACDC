"""Geometry and paired accounting for frozen night views, independent of the trainer."""

import math

import numpy as np
import torch
from torch.nn import functional as F

WIDTH, HEIGHT, PAD = 1152, 648, 252


def choose_pivot(items):
    """Use only raw labels. Test both nested windows before ranking any pivot."""
    boxes = np.array([row["canvas"] for row in items], dtype=float).reshape(-1, 4)
    tiny = np.array([row["category"] in (0, 5) and row["raw_area"] < 64 for row in items])
    if not tiny.any():
        return None, "no_tiny"
    left, top, right, bottom = boxes.T
    if (
        not np.isfinite(boxes).all()
        or (left < 0).any()
        or (top < PAD).any()
        or (right > WIDTH).any()
        or (bottom > PAD + HEIGHT).any()
        or (right <= left).any()
        or (bottom <= top).any()
    ):
        raise ValueError("Invalid original canvas")

    # 6 is divisible by both zoom ratios. Ties use row-major order.
    py, px = np.mgrid[0 : HEIGHT + 1 : 6, 0 : WIDTH + 1 : 6].reshape(2, -1)
    safe = np.ones(px.size, dtype=bool)
    counts = np.zeros((3, px.size), dtype=np.int32)
    for scale in (2, 3):
        x = px - px // scale
        y = py - py // scale + PAD
        end_x, end_y = x + WIDTH // scale, y + HEIGHT // scale
        for is_tiny, (l, t, r, b) in zip(tiny, boxes, strict=True):
            visible = (l < end_x) & (r > x) & (t < end_y) & (b > y)
            inside = (l >= x) & (r <= end_x) & (t >= y) & (b <= end_y)
            short, long = sorted((r - l, b - t))
            usable = (short * scale > 2) and (long < short * 100)
            safe &= ~visible | (inside & usable)
            counts[2] += inside
            if scale == 3:
                counts[1] += inside
                if is_tiny:
                    counts[0] += inside
    eligible = np.flatnonzero(safe & (counts[0] > 0))
    if not len(eligible):
        return None, "no_safe_pair"
    for metric in counts:
        eligible = eligible[metric[eligible] == metric[eligible].max()]
    dist = (px[eligible] - WIDTH // 2) ** 2 + (py[eligible] - HEIGHT // 2) ** 2
    key = eligible[dist.argmin()]
    return (int(px[key]), int(py[key])), "zoom"


def project(items, pivot, scale):
    """Return the integer crop (in padded pixels) and original-order label identities."""
    if scale not in (2, 3) or pivot is None:
        raise ValueError("Expected a selected two- or three-fold view")
    x, y = pivot
    if not (0 <= x <= WIDTH and 0 <= y <= HEIGHT and x % 6 == y % 6 == 0):
        raise ValueError("Invalid pivot")
    x, y = x - x // scale, PAD + y - y // scale
    end_x, end_y = x + WIDTH // scale, y + HEIGHT // scale
    mapped = []
    for item in items:
        l, t, r, b = item["canvas"]
        if r <= x or l >= end_x or b <= y or t >= end_y:
            mapped.append(dict(item, loaded_id=None, view_box=None))
            continue
        short, long = sorted((r - l, b - t))
        if (
            l < x
            or t < y
            or r > end_x
            or b > end_y
            or short * scale <= 2
            or long >= short * 100
        ):
            raise ValueError("Truncated or unusable visible annotation")
        box = [(l - x) * scale, PAD + (t - y) * scale, (r - x) * scale, PAD + (b - y) * scale]
        mapped.append(dict(item, view_box=box))
    index = 0
    for row in mapped:
        if row["view_box"] is not None:
            row["loaded_id"] = index
            index += 1
    return (x, y, end_x, end_y), mapped


def magnify(image, crop):
    """Resample only the photometrically fixed content. Do not alter the source."""
    if image.shape != (3, WIDTH, WIDTH) or image.dtype != torch.uint8:
        raise ValueError("Expected a three-channel byte canvas")
    x, y, end_x, end_y = crop
    if (
        not (0 <= x < end_x <= WIDTH and PAD <= y < end_y <= PAD + HEIGHT)
        or (end_x - x, end_y - y) not in ((576, 324), (384, 216))
    ):
        raise ValueError("Unexpected crop bounds")
    part = image[None, :, y:end_y, x:end_x].float()
    pixels = F.interpolate(part, (HEIGHT, WIDTH), mode="bilinear", align_corners=False)
    result = image.clone()
    result[:, PAD : PAD + HEIGHT] = pixels[0].round().clamp(0, 255).to(image.dtype)
    return result


def paired_changes(baseline, candidate, field):
    """Pair by (training path, raw index). Missing observations cannot count as negatives."""
    if baseline.keys() != candidate.keys():
        raise ValueError("Changed raw denominator")
    result = {"kept": 0, "gained": 0, "lost_outside": 0, "lost_inside": 0, "neither": 0}
    for key, old in baseline.items():
        new = candidate[key]
        if any(not math.isfinite(row[field]) or row[field] < 0 for row in (old, new)):
            raise ValueError("Invalid observation")
        if new["stage"] == "outside" and new[field]:
            raise ValueError("Outside target has positive supervision")
        if old[field]:
            status = "kept" if new[field] else "lost_inside"
            if new["stage"] == "outside":
                status = "lost_outside"
        else:
            status = "gained" if new[field] else "neither"
        result[status] += 1
    return result
