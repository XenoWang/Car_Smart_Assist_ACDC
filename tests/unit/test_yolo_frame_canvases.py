"""Independent geometry, coordinate, and timing oracles for the opt-in B=1 canvas."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from car_smart_assist.perception.yolo_validator_canvas import FrameGeometry, with_validator_canvas

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/compare_yolo_frame_canvases.py"
SPEC = importlib.util.spec_from_file_location("canvas_compare_for_unit", SCRIPT)
assert SPEC and SPEC.loader
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)


@pytest.mark.parametrize(("source", "resized", "canvas", "top_left"), [
    ((1024, 2048), (480, 960), (512, 992), (16, 16)),
    ((1080, 1920), (540, 960), (576, 992), (18, 16)),
])
def test_known_validation_rectangles(source, resized, canvas, top_left):
    geo = FrameGeometry.for_aspect_group(source, 960, 32)
    assert (geo.resized, geo.canvas, geo.top_left) == (resized, canvas, top_left)


def test_odd_vertical_padding_preserves_content_and_channels():
    original = np.arange(3 * 8 * 3, dtype=np.uint8).reshape(3, 8, 3)
    before = original.copy()
    g = FrameGeometry.for_aspect_group((3, 8), 8, 4)
    # An 8 x 12 canvas has five extra rows, with the larger half below.
    expected = np.full((8, 12, 3), 114, np.uint8)
    expected[2:5, 2:10] = before
    np.testing.assert_array_equal(g.render(original), expected)
    np.testing.assert_array_equal(original, before)


def test_fresh_resize_and_inverse_use_the_validators_recorded_gain():
    g = FrameGeometry.for_aspect_group((4, 7), 8, 4)
    assert g.resized == (5, 8) and g.canvas == (8, 12) and g.top_left == (1, 2)
    boxes = torch.tensor([[2, 1, 8, 4.75], [-4, -2, 30, 20]], dtype=torch.float32)
    # Validator uses first ratio 5/4 in both axes; clip in ORIGINAL image coordinates.
    expected = torch.tensor([[0, 0, 4.8, 3], [0, 0, 7, 4]])
    torch.testing.assert_close(g.restore(boxes), expected, rtol=0, atol=1e-6)


def test_single_frame_predictor_boundary_maps_back_and_preserves_score_and_class():
    candidate = with_validator_canvas(object)()
    candidate.imgsz = (960, 960)
    candidate.model = SimpleNamespace(stride=32, names={0: "obstacle"})
    source = np.zeros((1024, 2048, 3), dtype=np.uint8)
    canvas, = candidate.pre_transform([source])
    assert canvas.shape == (512, 992, 3)
    pred = torch.tensor([[31, 46, 76, 136, 0.5, 0]])
    native = candidate.construct_result(pred, torch.empty(1, 3, 512, 992), source, "frame.png")
    assert native.orig_shape == (1024, 2048)
    assert native.boxes.data.tolist() == [[32, 64, 128, 256, 0.5, 0]]
    with pytest.raises(ValueError, match="single frame"):
        candidate.pre_transform([source, source])


def test_missed_target_retains_best_eligible_overlap_without_claiming_a_match():
    target = {"class_id": 8, "box": [0, 0, 4, 2]}
    result = {"native_detections": [[0, 0, 4, 2, 0.9, 8], [0, 0, 1, 2, 0.6, 8]],
              "eligible": [1], "matches": {}}
    assert comparison.target_detail(result, target, 0) == {
        "hit": False, "matched_score": None, "matched_iou": None, "best_same_class_final_iou": 0.25}


def frames(times):
    return [{"phase": "steady", "input_mode": mode, "iteration": 0, "input_index": i, "input_name": str(i),
             "actual_batch_size": 1, "full_perception_success": True, "route_success": True,
             "blind": False, "batch_wall_ms": t} for mode in ("arrays", "paths") for i, t in enumerate(times)]


def test_aggregate_throughput_and_tail_use_all_raw_paired_times():
    rounds = [{"current": frames([10, 30]), "validator_canvas": frames([20, 40])},
              {"current": frames([50, 90]), "validator_canvas": frames([40, 80])}]
    out = comparison.speed_comparison(rounds)
    for mode in ("arrays", "paths"):
        pooled = out["pooled"][mode]
        assert pooled["current"] == {"frames": 4, "fps": pytest.approx(4000 / 180), "p95_ms": pytest.approx(84, abs=1e-12, rel=0)}
        assert pooled["validator_canvas"]["p95_ms"] == pytest.approx(74, abs=1e-12, rel=0)
        assert pooled["candidate_minus_current"] == {"fps": 0, "p95_ms": pytest.approx(-10, abs=1e-12, rel=0)}
        assert out["rounds"][0][mode]["candidate_minus_current"]["fps"] == pytest.approx(2000 / 60 - 50)


def test_only_identical_completed_nonblind_observations_contribute_paired_time():
    a, b = frames([10, 100, 500]), frames([20, 200, 1000])
    for r in a:
        if r["input_index"] == 1:
            r.update(blind=True, full_perception_success=False)
    for r in b:
        if r["input_index"] == 2:
            r.update(route_success=False, full_perception_success=False)
    summary = comparison.speed_comparison([{"current": a, "validator_canvas": b}])
    pair = summary["rounds"][0]["arrays"]
    assert pair["current"] == {"frames": 1, "fps": 100, "p95_ms": 10}
    assert pair["validator_canvas"] == {"frames": 1, "fps": 50, "p95_ms": 20}
    assert pair["counts"]["current"] == {"attempted": 3, "blind": 1, "failed": 0, "full": 2}
    assert pair["counts"]["validator_canvas"] == {"attempted": 3, "blind": 0, "failed": 1, "full": 2}
    b[0]["input_name"] = "different"
    with pytest.raises(ValueError, match="frame identities"):
        comparison.speed_comparison([{"current": a, "validator_canvas": b}])
