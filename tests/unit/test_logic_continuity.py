"""Cross-stage safety, offline accounting and already-complete detector resumes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from car_smart_assist.advisory.generator import AdvisoryGenerator
from car_smart_assist.advisory.schema import PerceptionResult, TargetDirection, TargetObject
from car_smart_assist.config.policy import load_policy_config
from car_smart_assist.evaluation.coverage import paired_coverage
from car_smart_assist.inference.pipeline import InferencePipeline
from car_smart_assist.perception.visibility.gate import VisibilityLevel, VisibilityVerdict

ROOT = Path(__file__).resolve().parents[2]
RULES = Path("configs/model/advisory_llm.yaml")


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scene():
    return PerceptionResult(
        visibility_level="visible",
        object_detection_available=True,
        road_obstacle_detection_available=True,
        objects=[TargetObject("person", TargetDirection.LEADING, 80.0, 1.0, confidence=0.9)],
    )


def test_relative_root_is_bound_before_first_decision_and_allows_explicit_overrides(tmp_path, monkeypatch):
    config = tmp_path / "selected" / RULES
    config.parent.mkdir(parents=True)
    data = yaml.safe_load((ROOT / RULES).read_bytes())
    data["advisory"]["policy"]["min_confidence_for_clear"] = 0.95
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    args = dict(project_root="selected", require_visibility=False, device="cpu")
    selected = InferencePipeline.from_config({}, **args)
    override = InferencePipeline.from_config(
        {}, advisory_cfg={"policy": {"min_confidence_for_clear": 0.75}}, **args
    )
    monkeypatch.chdir(ROOT)
    high = selected.generator.generate(perception=scene())
    low = override.generator.generate(perception=scene())
    assert high.source == low.source == "policy"
    assert high.should_takeover and not low.should_takeover
    assert "target_confidence_low" in high.policy_details["risk"]["triggered"]


def test_missing_root_policy_fails_closed_and_does_not_override_a_lock(tmp_path):
    args = dict(project_root=tmp_path, require_visibility=False, device="cpu")
    regular = InferencePipeline.from_config({}, **args).generator
    missing = regular.generate(perception=scene())
    assert missing.source == "fallback" and missing.should_takeover
    blind = regular.generate(visibility=VisibilityVerdict(VisibilityLevel.BLIND, "fixture"))
    assert blind.source == "visibility_gate" and blind.should_takeover
    frozen = load_policy_config({"min_confidence_for_clear": 0.75}, path=ROOT / RULES)
    locked = InferencePipeline.from_config({}, advisory_policy=frozen, **args).generator
    ok = locked.generate(perception=scene())
    assert ok.source == "policy" and not ok.should_takeover
    with pytest.raises(ValueError, match="锁定"):
        AdvisoryGenerator(policy_config=frozen, policy_path=tmp_path / RULES)


@pytest.mark.parametrize("returned", [0, 1, 3])
def test_bad_gate_cardinality_keeps_invalid_frame_isolated(returned):
    visible = VisibilityVerdict(VisibilityLevel.VISIBLE, "ok", information=0.9)
    scorer = SimpleNamespace(score_arrays=lambda images: [object() for _ in images])
    gate = SimpleNamespace(judge_many=lambda scores: [visible] * returned)
    weather, detection = Mock(), Mock()
    pipeline = InferencePipeline(
        scorer=scorer, gate=gate, predictor=detection, weather_predictor=weather
    )
    rgb = np.zeros((12, 12, 3), dtype=np.uint8)
    first, bad, last = pipeline.run_batch([rgb, b"not an image", rgb.copy()])
    assert "input" in bad.skipped and "gate" not in bad.skipped
    for item in (first, last):
        assert "input" not in item.skipped and "gate" in item.skipped
        assert item.advisory.source == "fallback" and item.advisory.should_takeover
        assert item.visibility is None and item.perception is None
    weather.predict.assert_not_called()
    detection.predict.assert_not_called()


def test_benchmark_same_text_and_takeover_can_have_different_origins():
    benchmark = load_script("benchmark_pipeline")
    generator = AdvisoryGenerator()
    observed = scene()
    observed.objects[0].direction = TargetDirection.UNKNOWN
    decision = generator.generate(perception=observed)
    failure = generator.from_unavailable("configuration unavailable")
    assert decision.text == failure.text
    assert decision.should_takeover and failure.should_takeover
    base = dict(visibility={"level": "visible"}, weather={}, perception=observed.to_dict())
    valid = benchmark._branch_state(dict(base, advisory=decision.to_dict()))
    invalid = benchmark._branch_state(dict(base, advisory=failure.to_dict()))
    assert valid["route_success"] and valid["full_perception_success"]
    assert not invalid["route_success"] and not invalid["full_perception_success"]
    assert invalid["branches"]["advisory"] == "unavailable"


def empty_pair():
    advisory = dict(should_takeover=True, source="fallback", policy_details=None)
    view = dict(objects=[], object_detection_available=True, object_detection_classes=["person"])
    frame = dict(
        image="a", replay_ns=1, source_sha256="a" * 64,
        native=dict(blocked=False, perception=view, advisory=advisory),
        controlled={"far": {"advisory": {"should_takeover": False}}},
    )
    ref = dict(
        image="a", source_file_sha256="a" * 64, source="acdc", condition="night",
        valid_roi=True, targets=[{"class_id": 0}],
        arms={"candidate": dict(native_detections=[], eligible=[], matches={})},
    )
    return frame, ref


def test_fallback_keeps_detection_status_and_legacy_identity_is_explicit():
    frame, ref = empty_pair()
    summary, (row,) = paired_coverage([frame], [ref])
    assert row["group"] == "empty" and row["unmatched"] == 1 and row["trigger_codes"] is None
    assert summary["native"]["reliability_unknown"] == summary["native"]["requested"] == 1
    assert row["control_identity_verified"] == {"far": False}
    far = summary["controlled"]["far"]
    assert far["identity_verified"] == 0 and far["identity_unverified"] == 1
    assert far["cleared_with_unmatched"] == 1


@pytest.mark.parametrize("bad", [[], {}, {"risk": None}, {"risk": {"triggered": "invalid"}}])
def test_malformed_policy_record_does_not_silently_become_unknown(bad):
    frame, ref = empty_pair()
    frame["native"]["advisory"]["policy_details"] = bad
    with pytest.raises(ValueError, match="policy|trigger"):
        paired_coverage([frame], [ref])


@pytest.mark.parametrize("identity", [
    {"frame_id": "b", "capture_ns": 1},
    {"frame_id": "a", "capture_ns": 2},
    {"frame_id": "a", "capture_ns": True},
    {"frame_id": "a", "capture_ns": 1.0},
    {"frame_id": "a"},
    {"capture_ns": 1},
])
def test_partial_or_conflicting_identity_is_not_a_legacy_control(identity):
    frame, ref = empty_pair()
    case = frame["controlled"]["far"]
    case["geometry"] = {"status": "no_detections", "frame_id": "a", "capture_ns": 1}
    report, _ = paired_coverage([frame], [ref])
    assert report["controlled"]["far"]["identity_verified"] == 1
    case["geometry"] = {"status": "no_detections", **identity}
    with pytest.raises(ValueError, match="identity"):
        paired_coverage([frame], [ref])


def completed_step():
    metadata = dict(
        dataset_signature="source", train_args={"epochs": 8}, epochs_before_run=5,
        training_segment={"target_epochs": 8}, model_selection_contract={"imgsz": 960},
    )
    state = dict(epoch=3, best_checkpoint_sha256="b" * 64, checkpoint_sha256="c" * 64)
    return metadata, state


def test_early_stopping_summary_preserves_matching_metrics_and_is_repeatable(tmp_path):
    cli = load_script("train_detection")
    metadata, state = completed_step()
    p = tmp_path / "validation_summary.json"
    original = dict(
        **metadata, best_checkpoint_sha256="b" * 64, epochs_completed=4,
        validation_metrics={"fitness": 0.321}, manual_stop=True,
    )
    p.write_text(json.dumps(original), encoding="utf-8")
    text = cli._persist_completed_summary(p, metadata, state)
    assert text == p.read_text(encoding="utf-8")
    stored = json.loads(text)
    assert stored["validation_metrics"] == {"fitness": 0.321}
    assert stored["termination_reason"] == "early_stopping" and not stored["manual_stop"]
    assert stored["epochs_completed"] == 4 and stored["total_epochs_completed"] == 9
    assert stored["checkpoint_sha256"] == "c" * 64 and stored["training_complete"]
    assert cli._persist_completed_summary(p, metadata, state) == text
    assert not (tmp_path / "history").exists()


def test_stale_metrics_archived_and_new_summary_can_be_read_by_next_resume(tmp_path):
    cli = load_script("train_detection")
    metadata, state = completed_step()
    p = tmp_path / "validation_summary.json"
    old = dict(
        **metadata, epochs_completed=4, validation_metrics={"fitness": 0.92},
        best_checkpoint_sha256="a" * 64,
    )
    p.write_text(json.dumps(old), encoding="utf-8")
    before = p.read_bytes()
    cli._persist_completed_summary(p, metadata, state)
    archived, = (tmp_path / "history").glob("*.json")
    assert archived.read_bytes() == before
    result = json.loads(p.read_bytes())
    assert result["validation_metrics"] is None and result["best_checkpoint_sha256"] == "b" * 64
    assert result["model_selection_contract"] == {"imgsz": 960}
    cli.require_model_selection_contract(result, metadata["model_selection_contract"])


def test_failed_summary_publication_keeps_previous_bytes(tmp_path, monkeypatch):
    cli = load_script("train_detection")
    metadata, state = completed_step()
    p = tmp_path / "validation_summary.json"
    old = b'{"epochs_completed":4,"best_checkpoint_sha256":"' + b"b" * 64 + b'"}'
    p.write_bytes(old)
    original = Path.replace

    def fail_only_this_file(self, target):
        if target == p:
            raise OSError("simulated replace failure")
        return original(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_only_this_file)
        with pytest.raises(OSError, match="simulated replace failure"):
            cli._persist_completed_summary(p, metadata, state)
    assert p.read_bytes() == old
    assert not list(tmp_path.glob("*.tmp"))
