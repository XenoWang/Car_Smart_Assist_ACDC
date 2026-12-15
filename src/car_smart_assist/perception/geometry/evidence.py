"""Bind a trusted provider's synchronized measurements to native image detections."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from numbers import Real
from typing import Any

import numpy as np

from car_smart_assist.advisory.schema import PerceptionResult, TargetDirection, TargetObject
from car_smart_assist.data.image_input import ImageFrame, ImageInput

# Ground-plane range in metres, from ego rear axle centre to the target contact point.
EGO_RANGE = "ego_rear_axle_to_ground_contact_m"
Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class FrameKey:
    frame_id: str
    capture_ns: int
    rgb_sha256: str


@dataclass(frozen=True, slots=True)
class DetectionKey:
    """Exact class and xyxy coordinates in the original image, independent of array order."""

    category: str
    bbox: Box


@dataclass(frozen=True, slots=True)
class Measurement:
    target: DetectionKey
    distance_m: float | None
    distance_uncertainty_m: float | None
    direction: TargetDirection = TargetDirection.UNKNOWN


@dataclass(frozen=True, slots=True)
class GeometryPacket:
    frame: FrameKey
    source_id: str
    calibration_id: str
    reference: str
    measurements: tuple[Measurement, ...]


@dataclass(frozen=True, slots=True)
class GeometrySource:
    """Explicitly configured adapter. The caller authenticates it and owns sensor association."""

    source_id: str
    calibration_id: str
    lookup: Callable[[FrameKey, tuple[DetectionKey, ...]], GeometryPacket | None]


def rgb_digest(rgb: np.ndarray) -> str:
    """Digest normalized uint8 HWC pixels including dimensions, independent of file encoding."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("geometry requires normalized RGB8")
    digest = hashlib.sha256(f"RGB8:{rgb.shape[1]}x{rgb.shape[0]}:".encode("ascii"))
    digest.update(np.ascontiguousarray(rgb))
    return digest.hexdigest()


def _text(value: Any) -> bool:
    return type(value) is str and bool(value.strip())


def _number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _valid_key(key: DetectionKey, width: int, height: int) -> bool:
    if type(key) is not DetectionKey or not _text(key.category) or type(key.bbox) is not tuple:
        return False
    if len(key.bbox) != 4 or not all(_number(coord) for coord in key.bbox):
        return False
    x1, y1, x2, y2 = key.bbox
    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def _valid_measurement(item: Measurement) -> bool:
    if not isinstance(item.direction, TargetDirection):
        return False
    distance, sigma = item.distance_m, item.distance_uncertainty_m
    if distance is None:
        return sigma is None and item.direction is not TargetDirection.UNKNOWN
    # Do not let missing uncertainty become the policy's optional zero margin.
    return _number(distance) and distance > 0 and _number(sigma) and sigma >= 0


def _conflicts(native: TargetObject, item: Measurement) -> bool:
    """Compare only shared measurements. No uncalibrated tolerance or cross-source fusion."""
    if (
        native.direction in (TargetDirection.LEADING, TargetDirection.ONCOMING)
        and item.direction is not TargetDirection.UNKNOWN
        and native.direction != item.direction
    ):
        return True
    if item.distance_m is None or native.distance_m is None or not _number(native.distance_m):
        return False
    if native.distance_m != item.distance_m:
        return True
    return (
        native.distance_uncertainty_m is not None
        and native.distance_uncertainty_m != item.distance_uncertainty_m
    )


def attach_geometry(
    perception: PerceptionResult,
    image: ImageInput,
    rgb: np.ndarray,
    source: GeometrySource,
) -> dict[str, Any]:
    """Fill only empty geometry on a frame-local copy. No interpolation or temporal reuse."""
    if not perception.object_detection_available or not perception.objects:
        return {"status": "no_detections" if perception.object_detection_available else "unavailable"}
    if (
        not isinstance(image, ImageFrame) or not _text(image.frame_id)
        or type(image.capture_ns) is not int or image.capture_ns < 0
    ):
        return {"status": "missing_frame_identity"}
    if not isinstance(source, GeometrySource) or not _text(source.source_id) or not _text(source.calibration_id):
        return {"status": "invalid_source"}

    height, width = rgb.shape[:2]
    frame = FrameKey(image.frame_id, image.capture_ns, rgb_digest(rgb))
    details: dict[str, Any] = {
        "frame_id": frame.frame_id, "capture_ns": frame.capture_ns, "rgb_sha256": frame.rgb_sha256,
        "source_id": source.source_id, "calibration_id": source.calibration_id,
    }
    targets: list[DetectionKey] = []
    for obj in perception.objects:
        if obj.bbox is None:
            return {**details, "status": "invalid_detection"}
        key = DetectionKey(obj.category, obj.bbox)
        if not _valid_key(key, width, height):
            return {**details, "status": "invalid_detection"}
        targets.append(key)
    try:
        packet = source.lookup(frame, tuple(targets))
    except Exception:  # A failed sensor must not erase the frame's valid visual observations.
        return {**details, "status": "source_error"}
    if packet is None:
        return {**details, "status": "no_packet"}
    if type(packet) is not GeometryPacket or type(packet.measurements) is not tuple:
        return {**details, "status": "invalid_packet"}
    if not _text(packet.source_id) or packet.source_id != source.source_id:
        return {**details, "status": "source_mismatch"}
    if not _text(packet.calibration_id) or packet.calibration_id != source.calibration_id:
        return {**details, "status": "calibration_mismatch"}
    if (
        type(packet.frame) is not FrameKey or not _text(packet.frame.frame_id)
        or type(packet.frame.capture_ns) is not int or not _text(packet.frame.rgb_sha256)
        or packet.frame != frame
    ):
        return {**details, "status": "frame_mismatch"}
    if not _text(packet.reference) or packet.reference != EGO_RANGE:
        return {**details, "status": "reference_mismatch"}

    counts = Counter(targets)
    lookup: dict[DetectionKey, Measurement | None] = {}
    for item in packet.measurements:
        if type(item) is not Measurement or not _valid_key(item.target, width, height):
            return {**details, "status": "invalid_packet"}
        if item.target not in counts:
            return {**details, "status": "target_mismatch"}
        lookup[item.target] = None if item.target in lookup else item

    states = []
    for index, (obj, target) in enumerate(zip(perception.objects, targets, strict=True)):
        item = lookup.get(target)
        if counts[target] != 1 or (target in lookup and item is None):
            states.append("ambiguous")
        elif item is None:
            states.append("unmatched")
        elif (
            obj.distance_m is not None or obj.distance_uncertainty_m is not None
            or obj.direction is not TargetDirection.UNKNOWN
        ):
            states.append("already_populated")
            if _valid_measurement(item) and _conflicts(obj, item):
                # Keep both readings intact. Never pair one source's direction with the other's range.
                perception.geometry_conflicts[index] = replace(
                    obj,
                    direction=item.direction,
                    distance_m=float(item.distance_m) if item.distance_m is not None else None,
                    distance_uncertainty_m=(
                        float(item.distance_uncertainty_m)
                        if item.distance_uncertainty_m is not None else None
                    ),
                )
        elif not _valid_measurement(item):
            states.append("invalid_measurement")
        else:
            obj.direction = item.direction
            if item.distance_m is not None and item.distance_uncertainty_m is not None:
                obj.distance_m = float(item.distance_m)
                obj.distance_uncertainty_m = float(item.distance_uncertainty_m)
            complete = obj.direction is not TargetDirection.UNKNOWN and obj.distance_m is not None
            states.append("matched" if complete else "partial")
    if perception.geometry_conflicts:
        details["conflicting_targets"] = sorted(perception.geometry_conflicts)
    return {**details, "status": "processed", "targets": states, "reference": EGO_RANGE}
