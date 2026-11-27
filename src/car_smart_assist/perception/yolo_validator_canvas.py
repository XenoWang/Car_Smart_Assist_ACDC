"""Opt-in single-frame validation geometry for the PRD 8.31 comparison."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class FrameGeometry:
    original: tuple[int, int]
    resized: tuple[int, int]
    canvas: tuple[int, int]

    @classmethod
    def for_aspect_group(cls, original, size, stride):
        """Mirror BaseDataset.load_image and the homogeneous-aspect rect batch with pad=0.5."""
        h, w = original
        if min(h, w, size, stride) <= 0:
            raise ValueError("Positive frame dimensions, size and stride required")
        ratio = size / max(h, w)
        resized = tuple(min(size, math.ceil(side * ratio)) for side in (h, w))
        canvas = tuple(math.ceil((side / max(h, w)) * size / stride + 0.5) * stride for side in (h, w))
        return cls((h, w), resized, canvas)

    @property
    def top_left(self):
        return tuple((side - content) // 2 for side, content in zip(self.canvas, self.resized))

    def render(self, bgr):
        if bgr.shape != (*self.original, 3) or bgr.dtype != np.uint8:
            raise ValueError("Expected the original uint8 BGR frame")
        h, w = self.resized
        image = bgr if self.original == self.resized else cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        top, left = self.top_left
        return cv2.copyMakeBorder(image, top, self.canvas[0] - h - top, left, self.canvas[1] - w - left,
                                  cv2.BORDER_CONSTANT, value=(114, 114, 114))

    def restore(self, boxes):
        from ultralytics.utils.ops import scale_boxes

        h, w = self.original
        top, left = self.top_left
        # The validator passes (height ratio, width ratio) from the pre-letterbox resize.
        ratio_pad = ((self.resized[0] / h, self.resized[1] / w), (left, top))
        return scale_boxes(self.canvas, boxes, self.original, ratio_pad=ratio_pad)


def with_validator_canvas(base):
    """Keep the calibrated predictor, including its threshold selection and classwise NMS."""
    from ultralytics.engine.results import Results

    class ValidatorCanvasPredictor(base):
        def pre_transform(self, images):
            if len(images) != 1 or self.imgsz[0] != self.imgsz[1]:
                raise ValueError("The canvas comparison requires a single frame and square nominal imgsz")
            self.frame_geometry = FrameGeometry.for_aspect_group(
                images[0].shape[:2], int(self.imgsz[0]), int(self.model.stride))
            return [self.frame_geometry.render(images[0])]

        def construct_result(self, pred, img, orig_img, img_path):
            geometry = self.frame_geometry
            if tuple(img.shape[-2:]) != geometry.canvas or orig_img.shape[:2] != geometry.original:
                raise ValueError("Output geometry does not belong to this frame")
            pred[:, :4] = geometry.restore(pred[:, :4])
            return Results(orig_img, path=img_path, names=self.model.names, boxes=pred[:, :6])

    return ValidatorCanvasPredictor
