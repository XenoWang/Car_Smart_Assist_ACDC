"""External geometry must be bound to the correct frame and target before policy use."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from car_smart_assist.advisory.schema import PerceptionResult, TargetDirection, TargetObject
from car_smart_assist.data.image_input import ImageFrame
from car_smart_assist.inference.pipeline import InferencePipeline
from car_smart_assist.perception.geometry.evidence import (
    EGO_RANGE,
    DetectionKey,
    FrameKey,
    GeometryPacket,
    GeometrySource,
    Measurement,
)
from car_smart_assist.perception.visibility.scorer import InformationFeatures, VisibilityScore

LEAD = TargetDirection.LEADING
COME = TargetDirection.ONCOMING
UNKNOWN = TargetDirection.UNKNOWN
PIXELS = np.arange(12 * 16 * 3).astype(np.uint8).reshape(12, 16, 3)
FRAME = ImageFrame(PIXELS, frame_id="left/7", capture_ns=73)
IDENTITY = FrameKey("left/7", 73, hashlib.sha256(b"RGB8:16x12:" + PIXELS.tobytes()).hexdigest())
KEY = DetectionKey("car", (1.0, 1.0, 7.0, 6.0))
OTHER = DetectionKey("car", (9.0, 2.0, 14.0, 8.0))
CAR = TargetObject("car", bbox=KEY.bbox, confidence=0.9)
FAR = Measurement(KEY, 65.0, 1.0, LEAD)


class Scores:
    def score_arrays(self, images):
        return [
            VisibilityScore("fixture", 0.1, 0.2, 0.1, InformationFeatures(0.5, 6, 0.4, 0.3),
                            0.8 if np.any(im) else 0.0)
            for im in images
        ]


class Native:
    def __init__(self, *objects):
        self.result = PerceptionResult(
            objects=list(objects), object_detection_available=True,
            road_obstacle_detection_available=True,
        )

    def predict(self, image):
        return self.result


def pipeline(*objects):
    return InferencePipeline(scorer=Scores(), predictor=Native(*objects))


def packet(*observations):
    return GeometryPacket(IDENTITY, "fusion", "rig-1", EGO_RANGE, observations)


def source(value):
    return GeometrySource("fusion", "rig-1", lambda frame, targets: value)


@pytest.mark.parametrize(
    ("distance", "sigma", "direction", "level", "takeover"),
    [
        (65, 1, LEAD, "none", False),
        (51, 1, LEAD, "none", False),
        (31, 1, LEAD, "notice", False),
        (16, 1, LEAD, "warning", False),
        (16, 2, LEAD, "critical", True),
        (17, 1, COME, "critical", True),
        (17, 1, LEAD, "warning", False),
    ],
)
def test_reliable_ranges_and_strict_config_boundaries(distance, sigma, direction, level, takeover):
    # Independent expected cutoffs: (range - sigma) / (1.2 for oncoming) < 15, 30, 50.
    value = packet(Measurement(KEY, distance, sigma, direction))
    result = pipeline(CAR).run(FRAME, geometry_source=source(value))
    obj = result.perception.objects[0]
    assert (obj.bbox, obj.category, obj.confidence) == (KEY.bbox, "car", 0.9)
    assert (obj.distance_m, obj.distance_uncertainty_m, obj.direction) == (distance, sigma, direction)
    assert result.advisory.risk_level.value == level
    assert result.advisory.should_takeover is takeover
    assert result.advisory.policy_details["risk"]["reliable"] is True
    assert result.advisory.policy_details["unable_to_judge"] is False


def test_same_class_reordered_box_matches_and_unmatched_target():
    pipe = pipeline(CAR, replace(CAR, bbox=OTHER.bbox))
    close = Measurement(OTHER, 12, 0.5, COME)
    matched = pipe.run(FRAME, geometry_source=source(packet(close, FAR)))
    assert [x.distance_m for x in matched.perception.objects] == [65, 12]
    assert matched.advisory.policy_details["risk"]["primary_target_index"] == 1
    assert matched.advisory.risk_level.value == "critical"
    partial = pipe.run(FRAME, geometry_source=source(packet(close)))
    assert partial.geometry["targets"] == ["unmatched", "matched"]
    assert partial.advisory.policy_details["unable_to_judge"]
    assert partial.advisory.risk_level.value == "critical" and partial.advisory.should_takeover
    original = pipe.run(FRAME)
    assert "geometry" not in original.to_dict()
    assert all(x.distance_m is None and x.direction == UNKNOWN for x in original.perception.objects)
    assert original.advisory.should_takeover


@pytest.mark.parametrize(
    ("wrong", "status"),
    [
        (None, "no_packet"),
        ({}, "invalid_packet"),
        (replace(packet(FAR), frame=replace(IDENTITY, frame_id="right/7")), "frame_mismatch"),
        (replace(packet(FAR), frame=replace(IDENTITY, capture_ns=74)), "frame_mismatch"),
        (replace(packet(FAR), frame=replace(IDENTITY, rgb_sha256="0" * 64)), "frame_mismatch"),
        (replace(packet(FAR), source_id="other"), "source_mismatch"),
        (replace(packet(FAR), calibration_id="rig-0"), "calibration_mismatch"),
        (replace(packet(FAR), reference="rectified_camera_z_m"), "reference_mismatch"),
        (packet(replace(FAR, target=OTHER)), "target_mismatch"),
        (packet(replace(FAR, target=replace(KEY, category="truck"))), "target_mismatch"),
        (packet(FAR, replace(FAR, target=OTHER)), "target_mismatch"),
        (packet(replace(FAR, target=DetectionKey("car", (0, 0, 20, 12)))), "invalid_packet"),
    ],
)
def test_untrusted_or_wrong_identity_never_supplies_a_range(wrong, status):
    result = pipeline(CAR).run(FRAME, geometry_source=source(wrong))
    assert result.geometry["status"] == status
    assert result.perception.objects == [CAR] and result.advisory.should_takeover
    assert result.advisory.policy_details["unable_to_judge"]


@pytest.mark.parametrize(
    "invalid",
    [
        replace(FAR, distance_m=0), replace(FAR, distance_m=-1),
        replace(FAR, distance_m=True), replace(FAR, distance_m=float("inf")),
        replace(FAR, distance_uncertainty_m=None), replace(FAR, distance_uncertainty_m=-1),
        replace(FAR, distance_uncertainty_m=float("nan")),
        replace(FAR, distance_uncertainty_m=False), replace(FAR, direction="left"),
        replace(FAR, distance_m=None),
    ],
)
def test_invalid_measurement_stays_unknown_and_serializes(invalid):
    r = pipeline(CAR).run(FRAME, geometry_source=source(packet(invalid)))
    assert r.geometry["targets"] == ["invalid_measurement"]
    assert r.perception.objects == [CAR] and r.advisory.should_takeover
    json.dumps(r.to_dict(), allow_nan=False)


def test_duplicate_evidence_or_duplicate_detection_is_not_unique():
    conflict = packet(FAR, replace(FAR, distance_m=3))
    r = pipeline(CAR).run(FRAME, geometry_source=source(conflict))
    assert r.geometry["targets"] == ["ambiguous"]
    assert r.perception.objects == [CAR] and r.advisory.should_takeover
    duplicate = pipeline(CAR, replace(CAR)).run(FRAME, geometry_source=source(packet(FAR)))
    assert duplicate.geometry["targets"] == ["ambiguous", "ambiguous"]
    assert duplicate.perception.objects == [CAR, CAR] and duplicate.advisory.should_takeover


def test_partial_and_unreliable_evidence_never_clears_unknown():
    for obs, target, code in [
        (replace(FAR, distance_m=10, direction=UNKNOWN), CAR, "direction_unknown"),
        (Measurement(KEY, None, None, COME), CAR, "distance_unknown"),
        (replace(FAR, distance_uncertainty_m=33), CAR, "distance_uncertainty_high"),
        (FAR, replace(CAR, confidence=0.69), "target_confidence_low"),
    ]:
        r = pipeline(target).run(FRAME, geometry_source=source(packet(obs)))
        assert code in r.advisory.policy_details["risk"]["triggered"]
        assert r.advisory.should_takeover and r.advisory.policy_details["unable_to_judge"]
        if code == "direction_unknown":
            assert r.advisory.risk_level.value == "critical"


def test_capture_identity_binding_inside_mixed_batch_and_failure_isolation():
    calls = []

    def lookup(frame, targets):
        calls.append((frame, targets))
        if frame.frame_id == "bad-device":
            raise TimeoutError
        return packet(FAR)

    black = replace(FRAME, data=np.zeros_like(PIXELS))
    different = replace(FRAME, data=np.bitwise_not(PIXELS))
    frames = [b"broken", black, replace(FRAME, frame_id="bad-device"), FRAME, different,
              replace(FRAME, data=PIXELS[:, :, ::-1], pixel_format="BGR"), PIXELS]
    results = pipeline(CAR).run_batch(frames, geometry_source=GeometrySource("fusion", "rig-1", lookup))
    assert len(calls) == 4 and calls[1] == calls[3] == (IDENTITY, (KEY,))
    assert results[1].blocked and "input" in results[0].skipped
    assert results[2].geometry["status"] == "source_error"
    assert results[4].geometry["status"] == "frame_mismatch"
    assert results[6].geometry["status"] == "missing_frame_identity"
    assert [r.advisory.should_takeover for r in results] == [True, True, True, False, True, False, True]
    assert results[2].perception.objects == [CAR]


def test_no_detection_and_existing_evidence_are_preserved():
    empty = pipeline().run(FRAME, geometry_source=source(packet(FAR)))
    assert empty.geometry["status"] == "no_detections" and not empty.advisory.should_takeover
    native = replace(CAR, distance_m=8, distance_uncertainty_m=1, direction=LEAD)
    result = pipeline(native).run(FRAME, geometry_source=source(packet(FAR)))
    assert result.perception.objects == [native]
    assert result.geometry["targets"] == ["already_populated"]
    assert result.advisory.risk_level.value == "critical" and result.advisory.should_takeover


@pytest.mark.parametrize(
    ("native", "incoming", "level"),
    [
        ((65, 1, LEAD), (8, 1, COME), "critical"),
        ((8, 1, COME), (65, 1, LEAD), "critical"),
        ((17, 1, LEAD), (17, 1, COME), "critical"),
        ((17, 1, COME), (17, 1, LEAD), "critical"),
        ((16, 1, LEAD), (16, 2, LEAD), "critical"),
        ((65, 1, LEAD), (66, 1, LEAD), "unknown"),
        ((65, 1, LEAD), (65, 1, COME), "unknown"),
        ((65, 1, LEAD), (None, None, COME), "unknown"),
        ((8, 1, LEAD), (65, 33, LEAD), "critical"),
    ],
)
def test_conflicting_readings_keep_native_and_stronger_risk(native, incoming, level):
    prior = replace(CAR, distance_m=native[0], distance_uncertainty_m=native[1], direction=native[2])
    pipe = pipeline(prior)
    r = pipe.run(FRAME, geometry_source=source(packet(Measurement(KEY, *incoming))))
    details = r.advisory.policy_details
    assert r.perception.objects == [prior]
    assert r.geometry["conflicting_targets"] == [0]
    assert r.advisory.should_takeover and details["unable_to_judge"]
    assert r.advisory.risk_level.value == level and not details["risk"]["reliable"]
    assert details["risk"]["triggered"].count("geometry_conflict") == 1
    if level == "critical":
        assert details["risk"]["primary_target_index"] == 0
    serialized = json.loads(json.dumps(r.to_dict(), allow_nan=False))
    second = serialized["perception"]["geometry_conflicts"]["0"]
    assert (second["distance_m"], second["distance_uncertainty_m"], second["direction"]) == (
        incoming[0], incoming[1], incoming[2].value,
    )
    assert not pipe.predictor.result.geometry_conflicts
    assert "geometry_conflicts" not in pipe.run(FRAME).perception.to_dict()


def test_agreement_invalid_reading_and_wrong_frame_do_not_splice():
    prior = replace(CAR, distance_m=65, direction=LEAD, distance_uncertainty_m=1)
    for external in (
        packet(FAR),
        packet(Measurement(KEY, 5, None, COME)),
        replace(packet(Measurement(KEY, 5, 1, COME)), frame=replace(IDENTITY, capture_ns=222)),
    ):
        r = pipeline(prior).run(FRAME, geometry_source=source(external))
        assert not r.advisory.should_takeover and r.perception.objects == [prior]
        assert not r.perception.geometry_conflicts and "conflicting_targets" not in r.geometry
    partial = replace(CAR, direction=LEAD)
    only_distance = Measurement(KEY, 65, 1, UNKNOWN)
    r = pipeline(partial).run(FRAME, geometry_source=source(packet(only_distance)))
    assert r.perception.objects == [partial] and r.advisory.should_takeover
    assert r.advisory.policy_details["unable_to_judge"]


def test_conflict_at_second_target_preserves_index_and_low_score_gate():
    a = replace(CAR, distance_m=65, direction=LEAD, distance_uncertainty_m=1)
    b = replace(a, bbox=OTHER.bbox)
    external = source(packet(Measurement(OTHER, 8, 1, COME), FAR))
    r = pipeline(a, b).run(FRAME, geometry_source=external)
    assert r.advisory.policy_details["risk"]["primary_target_index"] == 1
    assert r.geometry["conflicting_targets"] == [1]
    low = pipeline(a, replace(b, confidence=0.69)).run(FRAME, geometry_source=external)
    assert low.advisory.policy_details["unable_to_judge"]
    triggers = low.advisory.policy_details["risk"]["triggered"]
    assert triggers.count("target_confidence_low") == 1 and "geometry_conflict" in triggers
    assert "target_distance_critical" not in triggers


def test_invalid_conflict_sidecar_cannot_mark_a_different_target_reliable():
    from car_smart_assist.advisory.generator import AdvisoryGenerator

    a = replace(CAR, distance_m=65, direction=LEAD, distance_uncertainty_m=1)
    for invalid in ({3: a}, {0: replace(a, bbox=OTHER.bbox)}, {0: None}, ["bad"]):
        p = PerceptionResult(
            visibility_level="visible", objects=[a], object_detection_available=True,
            geometry_conflicts=invalid,
        )
        adv = AdvisoryGenerator().from_perception(p)
        assert adv.should_takeover and adv.policy_details["unable_to_judge"]
        assert "geometry_conflict_invalid" in adv.policy_details["risk"]["triggered"]
        json.dumps(p.to_dict(), allow_nan=False)
