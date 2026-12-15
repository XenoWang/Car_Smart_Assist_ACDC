"""Offline coverage, display deduplication and trusted policy binding."""

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from car_smart_assist.advisory.generator import AdvisoryGenerator
from car_smart_assist.advisory.schema import PerceptionResult
from car_smart_assist.config.policy import load_policy_config
from car_smart_assist.evaluation.coverage import kitti_coverage, paired_coverage
from car_smart_assist.inference.recovery import _verified_policy

ROOT = Path(__file__).resolve().parents[2]


def test_weather_reason_appears_once_but_keeps_structured_evidence():
    p = PerceptionResult(
        visibility_level="degraded", weather_attributes=("fog", "rain"),
        object_detection_available=True,
    )
    adv = AdvisoryGenerator().from_perception(p)
    details = adv.policy_details
    shared = set(details["reasons"]) & set(details["risk"]["reasons"])
    assert len(shared) == 1 and adv.should_takeover
    reason = next(iter(shared))
    assert "fog" in reason and "rain" in reason and adv.evidence.count(reason) == 1
    assert details["risk"]["triggered"].count("weather_visibility_auxiliary_handover") == 1
    assert adv.evidence[0] == details["risk"]["reasons"][0]
    assert not AdvisoryGenerator().from_perception(replace(p, weather_attributes=("night",))).should_takeover


def fixture(name, count=1, *, available=True, blocked=False, roi=True):
    obj = {"category": "car", "bbox": [1, 1, 2, 2], "confidence": 0.9}
    view = {
        "object_detection_available": available, "object_detection_classes": ["car", "person"],
        "objects": [obj] if count else [],
    }
    rule = {"risk": {"triggered": ["direction_unknown"]}, "unable_to_judge": True}
    native = {"blocked": blocked, "perception": view,
              "advisory": {"should_takeover": True, "policy_details": rule}}
    control = {"advisory": {"should_takeover": False, "policy_details": {"unable_to_judge": False}}}
    a = {"image": name, "source_sha256": "a" * 64, "native": native,
         "controlled": {"far": control} if available and not blocked and roi else {}}
    scoring = {"native_detections": [[1, 1, 2, 2, 0.9, 0]] if count else [],
               "eligible": [0] if count else [], "matches": {"0": 0} if count else {}}
    b = {"image": name, "source_file_sha256": "a" * 64, "source": "acdc", "condition": "fog",
         "valid_roi": roi, "arms": {"candidate": scoring},
         "targets": [{"class_id": 0}, {"class_id": 1}]}
    return a, b


def test_coverage_zero_predictions_partial_and_unscored_are_separate():
    a, b = zip(fixture("nonempty"), fixture("empty", 0), fixture("no-coverage", roi=False),
               fixture("blind", blocked=True), fixture("fault", 0, available=False), strict=True)
    result, rows = paired_coverage(a, reversed(b))
    assert [row["unmatched"] for row in rows] == [1, 2, None, None, None]
    assert [row["group"] for row in rows] == [
        "missing_geometry", "empty", "unscored_roi", "blocked", "unavailable",
    ]
    assert result["native"]["frames"] == 5 and result["native"]["scored_frames"] == 2
    assert result["native"]["empty"] == 1 and result["native"]["nonempty_with_unmatched"] == 1
    assert result["native"]["matched"] == 1 and result["native"]["unmatched"] == 3
    far = result["controlled"]["far"]
    assert far["frames"] == 2 and far["cleared_with_unmatched"] == 2
    assert far["cleared_unmatched_labels"] == 3 and far["cleared_unscored"] == 0


def test_coverage_rejects_cross_run_joins_and_invalid_matches():
    a, b = fixture("one")
    with pytest.raises(ValueError):
        paired_coverage([a, a], [b, b])
    with pytest.raises(ValueError):
        paired_coverage([a], [dict(b, source_file_sha256="b" * 64)])
    with pytest.raises(ValueError):
        paired_coverage([a], [dict(b, image="two")])
    for wrong in [
        {"matches": {"1": 0}}, {"matches": {"0": 0, "1": 0}}, {"eligible": []},
        {"native_detections": [[1, 1, 2, 2, 0.6, 0]]}, {"eligible": [0, 0]},
    ]:
        tampered = copy.deepcopy(b)
        tampered["arms"]["candidate"].update(wrong)
        with pytest.raises(ValueError):
            paired_coverage([a], [tampered])


def test_kitti_separates_unpaired_from_empty_and_never_scores_blocked():
    person = {"category": "person", "xyz_camera": [0, 0, 9]}
    a = dict(image="a", eligible=[person, dict(person, xyz_camera=[0, 0, 15])], requested=False,
             detections=0, status="no_detections", matches=[])
    b = dict(a, image="b", detections=2, status="no_packet", requested=True)
    c = dict(b, image="c", status="reference_mismatch", matches=[dict(label_index=0, object_index=1)])
    d = dict(a, image="d", status="blocked", requested=True)
    report, rows = kitti_coverage([a, b, c, d])
    assert report["frames"]["empty_with_labels"] == 1
    assert report["frames"]["scored_frames"] == 3
    assert report["frames"]["unscored_frames"] == 1
    assert report["near_person_camera_z_2_to_15"] == {
        "labels": 3, "paired": 1, "unpaired_empty": 1, "unpaired_nonempty": 1,
        "empty_frames": 1, "nonempty_frames": 1,
    }
    assert rows[3]["unpaired_ids"] is None
    with pytest.raises(ValueError):
        kitti_coverage([dict(c, matches=c["matches"] * 2)])


def test_effective_policy_uses_selected_root_and_detects_drift(tmp_path):
    folder = tmp_path / "bundle"
    folder.mkdir()
    path = tmp_path / "configs/model/advisory_llm.yaml"
    path.parent.mkdir(parents=True)
    data = yaml.safe_load((ROOT / "configs/model/advisory_llm.yaml").read_text("utf-8"))
    data["advisory"]["policy"]["min_confidence_for_clear"] = 0.81
    path.write_text(yaml.safe_dump(data), "utf-8")
    approved = load_policy_config(path=path)
    with pytest.raises(ValueError, match="policy_lock"):
        _verified_policy(folder, tmp_path, "a" * 64)
    lock = {"format_version": 1, "profile_sha256": "a" * 64, "policy_sha256": approved.fingerprint()}
    (folder / "policy_lock.json").write_text(json.dumps(lock), "utf-8")
    path.write_text("# review\n" + yaml.safe_dump(data, sort_keys=False), "utf-8")
    frozen = _verified_policy(folder, tmp_path, "a" * 64)
    assert frozen.min_confidence_for_clear == 0.81
    with pytest.raises(ValueError):
        _verified_policy(folder, tmp_path, "b" * 64)
    data["advisory"]["policy"]["min_confidence_for_clear"] = 0.4
    path.write_text(yaml.safe_dump(data), "utf-8")
    assert frozen.min_confidence_for_clear == 0.81
    with pytest.raises(ValueError, match="摘要"):
        _verified_policy(folder, tmp_path, "a" * 64)
    with pytest.raises(ValueError):
        AdvisoryGenerator({"policy": {}}, policy_config=frozen)
