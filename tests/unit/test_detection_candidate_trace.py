"""Independent, hand-computable contracts for PRD 8.30 candidate evidence."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from car_smart_assist.perception.detection_candidate_trace import (
    STAGES, candidate_steps, compare_target, first_hit_difference, match_targets,
    overlaps, score_eligible, target_evidence,
)


def test_half_overlap_and_touching_or_degenerate_boxes():
    np.testing.assert_array_equal(
        overlaps([0, 0, 4, 2], [[0, 0, 2, 2], [4, 0, 6, 2], [1, 1, 1, 1]]), [0.5, 0, 0])


def test_class_tie_and_inclusive_threshold_preserve_original_winner():
    # The second proposal has a lower-scoring eligible class but its winning class fails.
    raw = torch.tensor([[2, 8], [2, 2], [4, 4], [4, 4],
                        [0.5, 0.51], [0.5, 0.6]], dtype=torch.float32)
    _, classes, ids, detected = candidate_steps(raw, [0.5, 0.7], 0.5, 10)
    assert classes.tolist() == [0, 1]
    assert ids["threshold"].tolist() == [0]
    assert detected.tolist() == [[0, 0, 4, 4, 0.5, 0]]


def test_rank_budget_same_class_nms_other_class_and_final_cutoff():
    # 0/1/2 share a box; 1 loses to 0, 2 has a different class. 3/4 are disjoint.
    raw = torch.tensor([[2, 2, 2, 10, 20], [2] * 5, [4] * 5, [4] * 5,
                        [0.95, 0.90, 0, 0.7, 0.6], [0, 0, 0.85, 0, 0]], dtype=torch.float32)
    _, _, ids, detected = candidate_steps(raw, [0.25, 0.25], 0.5, max_det=2, max_nms=4)
    assert {k: v.tolist() for k, v in ids.items()} == {
        "threshold": [0, 1, 2, 3, 4], "max_nms": [0, 1, 2, 3], "nms": [0, 2, 3], "max_det": [0, 2]}
    assert detected[:, 5].tolist() == [0, 1]


def test_roi_boundary_supervised_classes_and_unlabelled_pixels():
    roi = np.array([[True, False], [False, True]])
    detections = np.array([[0, 0, 1, 1, 0.8, 8], [1, 0, 2, 1, 0.8, 8],
                           [1, 1, 2, 2, 0.8, 0], [2, 0, 3, 1, 0.8, 8],
                           [-2, 0, -1, 1, 0.8, 8], [1, 1, 2, 2, 0.8, 8]])
    assert score_eligible(detections, [8], roi).tolist() == [True, False, False, False, False, True]


def test_matching_uses_all_sizes_confidence_order_and_stable_ties():
    targets = [{"box": [0, 0, 2, 2], "class_id": 8}, {"box": [0, 0, 4, 2], "class_id": 8}]
    detections = np.array([[0, 0, 4, 2, 0.5, 8], [0, 0, 4, 2, 0.9, 8],
                           [0, 0, 2, 2, 0.5, 8], [0, 0, 2, 2, 1, 0]])
    assert match_targets(targets, detections, [True] * 4) == {1: 1, 0: 0}


def test_native_to_canvas_and_first_loss_at_coordinate_mapping():
    target = {"box": [1, 2, 3, 4], "class_id": 8}
    raw = np.zeros((13, 1), dtype=np.float32)
    raw[:, 0] = [8, 12, 4, 4, *([0.0] * 8), 0.75]
    ids = {k: np.array([0]) for k in ("threshold", "max_nms", "nms", "max_det")}
    common = (target, raw, np.array([[6, 10, 10, 14]]), np.array([8]), ids)
    args = ([2, 2, 4, 6], [0.25] * 9)
    a = target_evidence(*common, np.array([[1, 2, 3, 4, 0.75, 8]]), np.array([True]), 0, *args)
    b = target_evidence(*common, np.array([[5, 6, 7, 8, 0.75, 8]]), np.array([True]), None, *args)
    assert a["best_raw"] == {"id": 0, "iou": 1, "scores": [0] * 8 + [0.75], "best_class": 8,
                             "obstacle_is_best": True, "threshold_of_best_class": 0.25,
                             "target_class_threshold": 0.25}
    assert a["counts"] == dict.fromkeys(STAGES, 1)
    assert a["matched_raw_id"] == 0
    assert b["counts"] == {**dict.fromkeys(STAGES, 1), "native_coordinates": 0, "roi": 0, "one_to_one": 0}
    assert first_hit_difference(a["counts"], b["counts"]) == "native_coordinates"


@pytest.mark.parametrize(("single_hit", "common_hit", "controlled", "expected"), [
    (True, False, True, "canvas_change_reproduces_target_stage_difference"),
    (False, False, True, "batch_change_reproduces_target_stage_difference"),
    (True, True, True, "difference_persists_on_shared_canvas"),
    (True, False, False, "undetermined_input_control"),
])
def test_controlled_target_conclusions(single_hit, common_hit, controlled, expected):
    def counts(hit):
        return {**dict.fromkeys(STAGES, 1), **dict.fromkeys(STAGES[2:], int(hit))}
    routes = {"validator_batch": counts(True), "validator_single": counts(single_hit),
              "validator_common": counts(common_hit), "adapter": counts(False)}
    result = compare_target((True, False), routes, controlled, True, True)
    assert result["assessment"] == expected
    assert result["first_natural_hit_difference"] == "threshold"


def test_unreproduced_historical_gap_stays_undetermined():
    counts = dict.fromkeys(STAGES, 0)
    routes = {k: counts for k in ("validator_batch", "validator_single", "validator_common", "adapter")}
    result = compare_target((True, False), routes, True, True, True)
    assert result["assessment"] == "undetermined_historical_gap_not_reproduced"
    assert result["first_natural_hit_difference"] is None
