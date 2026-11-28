"""Operating point, paired quality support and throughput criteria for full-pipeline timing."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import benchmark_yolo_locked_canvases as bench


def record(mode, image, index, milliseconds, full=True):
    return dict(input_mode=mode, phase="steady", iteration=0, input_index=index, input_name=image,
                actual_batch_size=1, batch_wall_ms=milliseconds, full_perception_success=full,
                route_success=True, blind=not full)


def test_quality_gain_counts_only_common_full_frames_and_order_reversal_is_visible():
    gains = {"a": 2, "b": -1}
    def arm(a_ms, b_ms, include_b):
        return [r for mode in ("arrays", "paths") for r in
                (record(mode, "a", 0, a_ms), record(mode, "b", 1, b_ms, include_b))]
    rounds = [{"current": arm(20, 20, True), "validator_canvas": arm(10, 20, False)},
              {"current": arm(20, 20, True), "validator_canvas": arm(40, 40, True)}]
    res = bench.summarize_cost(rounds, gains)
    for mode in ("arrays", "paths"):
        r1, r2 = (r[mode] for r in res["rounds"])
        assert [r1["net_hits_on_common_frames"], r2["net_hits_on_common_frames"]] == [2, 1]
        assert r1["counts"]["validator_canvas"] == {"attempted": 2, "full": 1, "blind": 1, "failed": 0}
        pooled = res["pooled"][mode]
        assert pooled["current"]["fps"] == 50 and pooled["current"]["meets_30fps_and_p95"]
        # 10, 40, 40 ms yield 33.3 FPS and P95 = 40 ms, which misses the latency target.
        assert pooled["validator_canvas"]["fps"] == pytest.approx(100 / 3)
        assert pooled["validator_canvas"]["p95_ms"] == 40
        assert not pooled["validator_canvas"]["meets_30fps_and_p95"]
        assert pooled["same_delta_sign_across_orders"] == {"fps": False, "p95_ms": False}


def test_empty_full_route_intersection_has_no_latency_or_target_verdict():
    arms = {a: [record(m, "x", 0, 3, full=False) for m in ("arrays", "paths")] for a in bench.ARMS}
    res = bench.summarize_cost([arms, arms], {"x": 9})
    for mode in ("arrays", "paths"):
        assert res["rounds"][0][mode]["net_hits_on_common_frames"] == 0
        row = res["pooled"][mode]
        assert row["current"] == dict(frames=0, fps=None, p95_ms=None, meets_30fps_and_p95=None)
        assert row["same_delta_sign_across_orders"] == {"fps": None, "p95_ms": None}


@pytest.mark.parametrize("arm,expected", [("current", 0.25), ("validator_canvas", 0.5)])
def test_locked_threshold_reaches_actual_postprocessing_and_other_classes_keep_their_threshold(arm, expected):
    import torch

    original = {"car": 0.8, "road_obstacle": 0.1}
    detector = SimpleNamespace(class_thresholds=original, confidence=0.2)
    lock = {"thresholds": {"current": 0.25, "validator_canvas": 0.5},
            "identity": {arm: {"class_thresholds": {"car": 0.8, "road_obstacle": expected}, "confidence": 0.2}}}
    det = bench.configure_detector(detector, arm, lock)
    # Independent non-overlapping raw boxes. The obstacle scores straddle the two locked values.
    raw = torch.tensor([[[10, 30, 50, 70], [10, 10, 10, 10], [2, 2, 2, 2], [2, 2, 2, 2],
                         [0.1, 0.1, 0.75, 0.875], [0.25, 0.5, 0.05, 0.05]]])
    instance = object.__new__(det.predictor_class)
    instance.model = SimpleNamespace(names={0: "car", 1: "road_obstacle"}, end2end=False)
    instance.args = SimpleNamespace(iou=0.5, max_det=100, agnostic_nms=False, task="detect")
    instance.construct_results = lambda outputs, image, native: outputs
    observed, = instance.postprocess(raw, None, [])
    assert observed[:, 4:].tolist() == ([[0.875, 0], [0.5, 1], [0.25, 1]] if arm == "current"
                                        else [[0.875, 0], [0.5, 1]])
    assert original == {"car": 0.8, "road_obstacle": 0.1}
    detector.class_thresholds = {**original, "car": 0.3}
    with pytest.raises(ValueError, match="calibration"):
        bench.configure_detector(detector, arm, lock)
