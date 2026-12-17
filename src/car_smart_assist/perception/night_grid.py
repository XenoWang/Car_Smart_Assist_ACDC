"""Opt-in integer translation for night training samples with a missing anchor center."""
from __future__ import annotations

import numpy as np
import torch

# Use both signs at half a stride so that an edge does not rule out the other direction.
_OFFSETS = np.array(sorted(
    ((dx, dy) for dy in range(-4, 5) for dx in range(-4, 5)),
    key=lambda p: (p[0] ** 2 + p[1] ** 2, p[1], p[0]),
), dtype=np.int32)
_MARGIN = 0.001  # input pixels, far enough from float32 rounding at a grid boundary


def _has_center(lo: np.ndarray, hi: np.ndarray, margin: float) -> np.ndarray:
    """Test for a center strictly inside both axes on the same detection level."""
    found = np.zeros(lo.shape[:-1], dtype=bool)
    for stride in (8, 16, 32):
        first = np.floor((lo + margin - stride / 2) / stride) + 1
        center = (np.maximum(first, 0) + 0.5) * stride
        found |= (center < hi - margin).all(axis=-1)
    return found


def choose_shift(
    boxes: np.ndarray, classes: np.ndarray, side: int, source_edges: np.ndarray,
) -> tuple[int, int]:
    """Select a whole-image offset for formatted, normalized xywh training labels."""
    if not len(boxes):
        return 0, 0
    if (boxes.shape != (len(classes), 4) or source_edges.ndim != 2 or source_edges.shape[1] != 4
            or len(source_edges) < len(boxes) or not np.isfinite(source_edges).all()
            or not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= 0)):
        raise ValueError("Invalid night alignment geometry")
    centers = boxes[None, :, :2] + (_OFFSETS.astype(np.float32) / side)[:, None, :]
    half = boxes[:, 2:] * side / 2
    lo, hi = (centers * side - half).astype(np.float64), (centers * side + half).astype(np.float64)
    before = _has_center(lo[0], hi[0], 1e-9)
    tiny = (boxes[:, 2:].astype(np.float64) * 960).prod(axis=1) < 256
    focus = np.isin(classes, (0, 5)) & tiny & ~before
    if not focus.any():
        return 0, 0

    # Protect even annotations that the upstream geometric size filter discarded.
    lower = source_edges[:, :2].min(axis=0)
    upper = source_edges[:, 2:].max(axis=0)
    safe = ((_OFFSETS + lower >= -_MARGIN) & (_OFFSETS + upper <= side + _MARGIN)).all(axis=1)
    safe &= ((lo >= -_MARGIN) & (hi <= side + _MARGIN)).all(axis=(1, 2))
    after = _has_center(lo, hi, _MARGIN)
    safe &= after[:, before].all(axis=1)
    gains = after[:, focus].sum(axis=1)
    gains[~safe] = 0
    if not gains.any():
        return 0, 0
    best = int(gains.argmax())
    return int(_OFFSETS[best, 0]), int(_OFFSETS[best, 1])


def align_night_sample(sample: dict, row: dict, content_hw: tuple[int, int]) -> tuple[int, int]:
    """Move pixels and every retained label together. Only called on the training loader."""
    if row["dataset"] != "acdc" or row["split"] != "train" or row["condition"] != "night":
        return 0, 0
    if row.get("roi_mask") is not None or row["supervised_classes"] != list(range(8)):
        raise ValueError("Night alignment requires ACDC full-frame traffic supervision")
    image, boxes = sample["img"], sample["bboxes"]
    height, side = image.shape[-2:]
    h, w = content_hw
    if height != side or side % 32 or w != side or not 0 < h < side:
        raise ValueError("Night alignment requires a square, width-fitted training canvas")
    if not len(boxes):
        return 0, 0
    top = (side - h) // 2
    source = np.asarray(row["boxes"], dtype=np.float64).reshape(-1, 5)
    xy = source[:, 1:3] * (w, h) + (0, top)
    half = source[:, 3:5] * (w, h) / 2
    edges = np.column_stack((xy - half, xy + half))
    dx, dy = choose_shift(boxes.numpy(), sample["cls"].numpy().reshape(-1), side, edges)
    if not (dx or dy):
        return 0, 0

    shifted = torch.empty_like(image)
    # Use the transformed letterbox color and never wrap pixels across the image.
    shifted[:] = image[:, :1, :1]
    dst_x, dst_y = max(dx, 0), max(dy, 0)
    src_x, src_y = max(-dx, 0), max(-dy, 0)
    width, height = side - abs(dx), side - abs(dy)
    shifted[:, dst_y:dst_y+height, dst_x:dst_x+width] = image[:, src_y:src_y+height, src_x:src_x+width]
    moved = boxes.clone()
    moved[:, :2] += boxes.new_tensor((dx, dy)) / side
    sample.update(img=shifted, bboxes=moved)
    return dx, dy
