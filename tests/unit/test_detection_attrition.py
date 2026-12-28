"""Independent small grids and hand-written stage traces for first-loss attribution."""

import json

import numpy as np
import pytest
from _detection_attrition import CHAIN, analyze_frame


GT = [0, 0, 10, 10]
SHIFT = [4, 0, 14, 10]  # IoU = 6 / 14 with GT, below 1/2.


def frame(boxes, scores, passed=(), pool=(), kept=(), final=(), *,
          categories=(3,), gain=1.0, pad=(0, 0), **kwargs):
    return dict(
        targets=[dict(raw_id=i, class_id=c, box=GT) for i, c in enumerate(categories)],
        boxes=np.array(boxes, np.float32).reshape(-1, 4),
        scores=np.array([[row.get(c, 0) for c in range(9)] for row in scores],
                        np.float32).reshape(-1, 9),
        steps={k: np.array(v, np.int64) for k, v in (
            ("threshold", passed), ("max_nms", pool), ("nms", kept), ("max_det", final)
        )},
        thresholds=[0.5] * 9, width=100, height=100, gain=gain, pad=pad,
        matches=kwargs.pop("matches", {}), **kwargs,
    )


def one(data):
    row, = analyze_frame(**data)
    json.dumps(row, allow_nan=False)
    return row


def test_geometry_requires_half_iou_even_at_peak_score_and_preserves_empty_frames():
    empty = one(frame([], []))
    assert empty["stage"] == "geometry" and empty["best_iou"] is None
    assert empty["counts"] == dict.fromkeys(CHAIN, 0)
    row = one(frame([SHIFT], [{3: 1}], [0], [0], [0], [0]))
    assert row["stage"] == "geometry" and row["best_true"] is None
    assert row["global_true"]["iou"] == pytest.approx(3 / 7)
    assert row["level_iou"] == {"8": pytest.approx(3 / 7), "16": None, "32": None}


def test_original_winner_includes_obstacle_and_tie_uses_first_class():
    # Both true scores reach 0.5. Neither candidate wins as a motorcycle.
    data = frame([GT, GT], [{3: 0.8, 8: 0.9}, {1: 0.5, 3: 0.5}],
                 [0, 1], [0, 1], [0, 1], [0, 1])
    row = one(data)
    assert row["stage"] == "best_class" and row["best_winner"] is None
    assert row["lost_class_above_threshold"] == 2 and row["below_threshold"] == 0
    assert row["best_true"]["winner"] == row["best_true"]["rival"] == 8
    assert row["best_true"]["margin"] == pytest.approx(-0.1)
    assert row["wrong_final"]["anchor"] == 0
    data["thresholds"][8] = 0.95
    data["steps"] = {k: np.array([1]) for k in data["steps"]}
    # Losing top class cannot fall back to the second-best eligible one.
    assert one(data)["wrong_final"]["anchor"] == 1


def test_failure_only_when_last_eligible_anchor_disappears():
    data = frame(
        [GT, [0, 0, 5, 10], [0, 0, 7, 10]],
        [{6: 0.1, 5: 0.2}, {6: 0.6, 4: 0.7}, {6: 0.4, 1: 0.3}],
        [1], [1], [1], [1], categories=(6,),
    )
    row = one(data)
    assert row["stage"] == "threshold"
    assert row["survivors"]["geometry"] == [0, 1, 2]
    assert row["survivors"]["best_class"] == [2]
    assert (row["wrong_winner"], row["lost_class_above_threshold"], row["below_threshold"]) == (2, 1, 2)
    assert [row[k]["anchor"] for k in ("best_iou", "best_true", "best_winner")] == [0, 1, 2]
    assert row["best_winner"]["gap"] == pytest.approx(-0.1)
    assert row["best_true"]["iou"] == 0.5


def test_clipping_rescues_geometry_and_exact_cutoff_in_the_correct_image():
    # The canvas box extends into the upper padding. Its IoU before clipping
    # is 1/3. At gain 2, removing pad 40 and clipping gives exactly the GT.
    data = frame([[0, 0, 20, 60]], [{3: 0.7}], [0], [0], [0], [0],
                 gain=2, pad=(0, 40), matches={0: 0})
    data["thresholds"][3] = 0.7  # stored FP32 score is just below Python float 0.7
    row = one(data)
    assert row["stage"] == "matched" and row["matched_anchor"] == 0
    assert row["counts"] == dict.fromkeys(CHAIN, 1)
    assert (row["unclipped_count"], row["clip_gained"], row["clip_lost"]) == (0, 1, 0)
    assert row["best_iou"]["raw_iou"] == pytest.approx(1 / 3)
    assert row["best_true"]["box"] == GT and row["best_true"]["gap"] == 0


def test_pre_nms_and_output_caps_have_distinct_loss_stages():
    boxes, scores = [GT, GT], [{3: 0.6}, {1: 0.9}]
    early = one(frame(boxes, scores, [0, 1], [1], [1], [1], max_nms=1))
    late = one(frame(boxes, scores, [0, 1], [0, 1], [1, 0], [1], max_det=1))
    assert early["stage"] == "max_nms" and early["survivors"]["threshold"] == [0]
    assert late["stage"] == "max_det" and late["survivors"]["nms"] == [0]
    assert not early["suppressions"] and not late["suppressions"]


@pytest.mark.parametrize("higher", [0.75, 0.875])
def test_nms_same_class_suppressor_can_miss_target_including_ties(higher):
    # Suppressor and proposal overlap 8/12. The suppressor itself misses GT.
    data = frame([[2, 0, 12, 10], SHIFT], [{3: 0.75}, {3: higher}],
                 [0, 1], [0, 1], [1], [1])
    row = one(data)
    assert row["stage"] == "nms"
    evidence, = row["suppressions"]
    assert (evidence["anchor"], evidence["by"], evidence["tied_score"]) == (0, 1, higher == 0.75)
    assert evidence["iou"] == pytest.approx(2 / 3)


def test_suppression_and_success_can_coexist_nms_is_not_done_on_clipped_boxes():
    # Proposals 0 and 1 have identical clipped coordinates but canvas IoU
    # exactly 0.5, so both remain. Proposal 2 is a duplicate of 1.
    row = one(frame(
        [[0, -10, 10, 10], GT, GT], [{3: 0.9}, {3: 0.8}, {3: 0.7}],
        [0, 1, 2], [0, 1, 2], [0, 1], [0, 1], matches={0: 0},
    ))
    assert row["stage"] == "matched" and row["counts"]["nms"] == 2
    assert row["owners"] == [dict(anchor=0, detection=0, raw_id=0),
                             dict(anchor=1, detection=1, raw_id=None)]
    assert row["suppressions"] == [dict(anchor=2, by=1, iou=1.0, tied_score=False)]


def test_unique_competition_winner_and_unrelated_class_preserve_raw_identity():
    data = frame([GT, GT], [{3: 0.75}, {0: 0.9}], [0, 1], [0, 1], [1, 0], [1, 0],
                 categories=(0, 3, 3), matches={0: 0, 1: 1})
    first, second = analyze_frame(**data)
    assert first["raw_id"] == 1 and first["matched_anchor"] == 0
    assert second["raw_id"] == 2 and second["stage"] == "one_to_one"
    assert second["owners"] == [dict(anchor=0, detection=1, raw_id=1)]
    assert second["counts"]["max_det"] == 1 and second["counts"]["one_to_one"] == 0
    for wrong in ({0: 0}, {0: 0, 2: 1}, {0: 0, 1: 1, 2: 1}, {0: 1, 1: 0}):
        with pytest.raises(ValueError, match="ownership"):
            analyze_frame(**(data | {"matches": wrong}))


def test_stride_boundaries_are_global_anchor_indices():
    boxes = np.zeros((25921, 4), np.float32)
    scores = np.zeros((25921, 9), np.float32)
    boxes[20735] = [0, 0, 2, 10]
    boxes[20736] = [0, 0, 7, 10]
    boxes[25920] = GT
    scores[20736, 3] = 0.25
    scores[25920, 3] = 0.125
    row = one(frame([], []) | dict(boxes=boxes, scores=scores))
    assert row["level_iou"] == {"8": 0.2, "16": 0.7, "32": 1.0}
    assert row["best_true"]["stride"] == 16 and row["best_iou"]["stride"] == 32


@pytest.mark.parametrize("key, value", [
    ("threshold", []), ("max_nms", [0]), ("max_nms", [-1]), ("nms", [2]),
    ("nms", [0, 0]), ("nms", [0]), ("nms", [1, 0]), ("max_det", [1]),
])
def test_inconsistent_trace_rejected(key, value):
    data = frame([GT, GT], [{3: 1}, {6: 0.8}], *([[0, 1]] * 4), matches={0: 0})
    data["steps"][key] = np.array(value, dtype=np.int64)
    with pytest.raises(ValueError):
        analyze_frame(**data)


@pytest.mark.parametrize("change", [
    dict(scores=np.zeros((1, 9), np.float16)), dict(scores=np.full((1, 9), np.nan, np.float32)),
    dict(scores=np.zeros((1, 8), np.float32)), dict(gain=0), dict(max_det=0),
    dict(width=0), dict(nms_iou=-1), dict(thresholds=[0.5] * 8),
    dict(targets=[dict(raw_id=1, class_id=3, box=GT)]),
    dict(boxes=np.array([[0, 10, 10, 9]], np.float32)),
])
def test_invalid_metadata_rejected(change):
    with pytest.raises(ValueError):
        analyze_frame(**(frame([GT], [{3: 0.25}]) | change))
