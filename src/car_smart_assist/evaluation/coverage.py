"""Join offline detection evidence with takeover decisions. Never imported by inference."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

Record = dict[str, Any]


def _flag(value: Any, field: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{field} must be boolean")
    return value


def _index(records: Iterable[Record]) -> dict[str, Record]:
    indexed = {}
    for frame in records:
        name = frame["image"]
        if not isinstance(name, str) or not name or name in indexed:
            raise ValueError(f"Invalid or duplicated frame ID: {name!r}")
        indexed[name] = frame
    if not indexed:
        raise ValueError("No frame records")
    return indexed


def _policy_details(advisory: Record) -> Record | None:
    details = advisory.get("policy_details")
    if details is not None and not isinstance(details, dict):
        raise ValueError("Invalid policy details")
    return details


def _join_predictions(frame: Record, truth: Record, arm: str) -> Record:
    identity = frame.get("source_sha256", frame.get("sha256"))
    if not isinstance(identity, str) or len(identity) != 64 or identity != truth["source_file_sha256"]:
        raise ValueError(f"Frame digest mismatch: {frame['image']}")
    result = frame["native"] if "native" in frame else frame["result"]
    perception = result.get("perception") or {}
    details = _policy_details(result["advisory"])
    row = dict(image=frame["image"], source=truth["source"], condition=truth["condition"],
               requested=_flag(result["advisory"]["should_takeover"], "should_takeover"),
               detections=None, eligible_predictions=None, annotations=None, matched=None,
               unmatched=None, unmatched_ids=None, trigger_codes=[],
               unable_to_judge=details.get("unable_to_judge") if details is not None else None)
    if _flag(result["blocked"], "blocked"):
        return dict(row, group="blocked")
    objects = perception.get("objects")
    if perception.get("object_detection_available") is not True or not isinstance(objects, list):
        return dict(row, group="unavailable")
    row["detections"] = len(objects)
    if not _flag(truth["valid_roi"], "valid_roi"):
        return dict(row, group="unscored_roi")
    predictions = truth["arms"][arm]
    names = perception["object_detection_classes"]
    if not names or len(set(names)) != len(names):
        raise ValueError("Invalid detection class list")
    boxes = [[*obj["bbox"], obj["confidence"], names.index(obj["category"])] for obj in objects]
    if boxes != predictions["native_detections"]:
        raise ValueError(f"Native boxes, order, scores or classes differ: {frame['image']}")
    targets, eligible = truth["targets"], predictions["eligible"]
    if len(set(eligible)) != len(eligible) or any(
        type(i) is not int or not 0 <= i < len(boxes) for i in eligible
    ):
        raise ValueError("Invalid eligible prediction indices")
    # Respect the archived scope: L&F only scores supervised obstacle boxes inside the ROI.
    matches = predictions["matches"]
    target_ids = {str(i) for i in range(len(targets))}
    if not isinstance(matches, dict) or any(
        key not in target_ids
        or type(idx) is not int or idx not in eligible
        or targets[int(key)]["class_id"] != boxes[idx][5]
        for key, idx in matches.items()
    ) or len(set(matches.values())) != len(matches):
        raise ValueError("Invalid one-to-one match evidence")
    missed = [i for i in range(len(targets)) if str(i) not in matches]
    # A fallback can still have valid detection evidence. Missing policy data stays unknown.
    triggers = None
    if details is not None:
        risk = details.get("risk")
        triggers = risk.get("triggered") if isinstance(risk, dict) else None
        if not isinstance(triggers, list) or not all(isinstance(x, str) for x in triggers):
            raise ValueError("Invalid risk trigger list")
    if not objects:
        group = "empty"
    elif triggers is None:
        group = "policy_unavailable"
    elif "target_confidence_low" in triggers:
        group = "low_confidence"
    elif "geometry_conflict" in triggers:
        group = "geometry_conflict"
    elif "direction_unknown" in triggers or "distance_unknown" in triggers:
        group = "missing_geometry"
    else:
        group = "other"
    row["trigger_codes"] = list(dict.fromkeys(triggers)) if triggers is not None else None
    return dict(row, group=group, eligible_predictions=len(eligible), annotations=len(targets),
                matched=len(matches), unmatched=len(missed), unmatched_ids=missed)


def _count(row: Record, requested: bool, unable: bool | None) -> Counter:
    if unable is not None:
        _flag(unable, "unable_to_judge")
    known = row["unmatched"] is not None
    missing = bool(row["unmatched"])
    return Counter(
        frames=1, requested=int(requested), scored_frames=int(known),
        unable_to_judge=int(unable is True), reliability_unknown=int(unable is None),
        unscored_frames=int(not known), empty=int(row["detections"] == 0),
        frames_with_unmatched=int(missing), nonempty_with_unmatched=int(missing and bool(row["detections"])),
        not_requested_with_unmatched=int(not requested and missing),
        annotations=row["annotations"] or 0, matched=row["matched"] or 0,
        unmatched=row["unmatched"] or 0,
    )


def _control_identity_verified(frame: Record, control: Record, detections: int | None) -> bool:
    """Check the control against the original frame before counting any change of decision."""
    geometry = control.get("geometry")
    if geometry is None:
        return False  # Historical advisory-only records have no independent frame identity.
    if not isinstance(geometry, dict):
        raise ValueError("Invalid controlled geometry")
    if geometry.get("status") == "no_detections":
        if detections != 0:
            raise ValueError("Controlled frame has inconsistent detection status")
        if "frame_id" not in geometry and "capture_ns" not in geometry:
            return False
    capture = geometry.get("capture_ns")
    if (
        geometry.get("frame_id") != frame["image"]
        or type(capture) is not int or capture < 0
        or type(frame.get("replay_ns")) is not int or capture != frame["replay_ns"]
    ):
        raise ValueError(f"Controlled frame identity mismatch: {frame['image']}")
    return True


def paired_coverage(
    frames: Iterable[Record], references: Iterable[Record], *, arm: str = "candidate",
) -> tuple[Record, list[Record]]:
    """Summarize the locked scoring population separately from each constructed control."""
    inputs, labels = _index(frames), _index(references)
    if inputs.keys() != labels.keys():
        raise ValueError("Frame populations differ")
    rows = []
    total, groups, sources, controls = Counter(), defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for name, frame in inputs.items():
        row = _join_predictions(frame, labels[name], arm)
        counts = _count(row, row["requested"], row["unable_to_judge"])
        total.update(counts)
        groups[row["group"]].update(counts)
        sources[row["source"]].update(counts)
        row["controlled_requests"] = {}
        row["control_identity_verified"] = {}
        for mode, control in frame.get("controlled", {}).items():
            verified = _control_identity_verified(frame, control, row["detections"])
            requested = _flag(control["advisory"]["should_takeover"], "controlled should_takeover")
            row["controlled_requests"][mode] = requested
            row["control_identity_verified"][mode] = verified
            counter = controls[mode]
            counter.update(identity_verified=int(verified), identity_unverified=int(not verified))
            details = _policy_details(control["advisory"])
            counter.update(_count(row, requested, details.get("unable_to_judge") if details is not None else None))
            cleared = row["requested"] and not requested
            counter.update(cleared=int(cleared), new_requests=int(not row["requested"] and requested),
                           cleared_with_unmatched=int(cleared and bool(row["unmatched"])),
                           cleared_unmatched_labels=row["unmatched"] if cleared and row["unmatched"] else 0,
                           cleared_unscored=int(cleared and row["unmatched"] is None))
        rows.append(row)
    return dict(native=total, by_source=dict(sources), by_group=dict(groups), controlled=dict(controls),
                arm=arm, scope="Only archived supervised matches. Controlled decisions share the same detections. "
                "Unmatched annotations are not takeover ground truth."), rows


def kitti_coverage(frames: Iterable[Record]) -> tuple[Record, list[Record]]:
    """Count label associations, keeping ambiguous/nonempty cases separate from empty output."""
    rows = []
    total, near = Counter(), Counter()
    for name, frame in _index(frames).items():
        count = frame["detections"]
        if type(count) is not int or count < 0:
            raise ValueError(f"Bad detection count: {name}")
        status = frame["status"]
        labels = frame["eligible"]
        matches = frame["matches"]
        ids, used = set(), set()
        for match in matches:
            i, k = match["label_index"], match["object_index"]
            if (type(i) is not int or type(k) is not int or not 0 <= i < len(labels)
                    or not 0 <= k < count or i in ids or k in used):
                raise ValueError(f"Invalid KITTI association: {name}")
            ids.add(i)
            used.add(k)
        requested = _flag(frame["requested"], "requested")
        total.update(frames=1, requested=int(requested))
        scored = status in ("no_detections", "reference_mismatch", "no_packet", "processed")
        if not scored:
            total["unscored_frames"] += 1
        else:
            if (status == "no_detections") != (count == 0):
                raise ValueError(f"Detection status and count differ: {name}")
            total.update(scored_frames=1, empty=int(count == 0), labels=len(labels), unique_pairs=len(ids),
                         empty_with_labels=int(not count and bool(labels)),
                         nonempty_with_unpaired=int(bool(count) and len(ids) < len(labels)))
        unpaired = [i for i in range(len(labels)) if i not in ids] if scored else None
        near_ids = []
        if scored:
            for i, gt in enumerate(labels):
                if gt["category"] != "person" or not 2 <= gt["xyz_camera"][2] < 15:
                    continue
                near["labels"] += 1
                if i in ids:
                    near["paired"] += 1
                else:
                    near_ids.append(i)
                    near["unpaired_nonempty" if count else "unpaired_empty"] += 1
            if near_ids:
                near["nonempty_frames" if count else "empty_frames"] += 1
        rows.append(dict(image=name, status=status, requested=requested, detections=count,
                         eligible_labels=len(labels), unique_pairs=len(ids) if scored else None,
                         unpaired_ids=unpaired, near_person_unpaired_ids=near_ids if scored else None))
    return dict(frames=total, near_person_camera_z_2_to_15=near,
                scope="KITTI associations only. No unique pair does not establish a detector miss. "
                "Camera Z is not ego distance."), rows
