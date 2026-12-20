"""Analytic oracles for box identity, assignment arbitration and gradient interactions."""

import numpy as np
import pytest
import torch
from _night_factorial import (
    ARMS,
    contests,
    effects,
    gradient_effects,
    paired_support,
    source_conflict,
)


def row(idx, flags, image="a"):
    result = dict(image=image, raw_id=idx)
    for name, flag in zip(ARMS, flags, strict=True):
        result[name] = dict(positive=int(flag), up=int(flag))
    return result


def test_exact_addition_with_disjoint_gains_and_distinct_image_local_ids():
    data = [row(0, "1111"), row(1, "0101"), row(0, "0011", "b"), row(2, "0000")]
    result = paired_support(data, "positive")
    assert result["gain_union"] == result["union_kept"] == 2
    assert result["gain_overlap"] == result["union_lost"] == 0
    assert result["counts"]["joint_gain"] == 2
    assert result["counts"]["interaction"] == 0
    assert result["lost_baseline"]["joint"] == 0


def test_overlap_saturates_counts_without_losing_a_target():
    data = [row(0, "0111"), row(1, "1111")]
    result = paired_support(data, "positive")
    assert result["counts"]["interaction"] == -1
    assert result["gain_overlap"] == result["union_kept"] == 1
    assert result["p1_gains_kept"] == result["p0_gains_kept"] == 1
    assert result["union_lost"] == 0


def test_equal_totals_can_hide_replacement_and_weaker_upward_support():
    data = [row(0, "1110"), row(1, "0100"), row(2, "0011"), row(3, "0001"), row(4, "0001")]
    data[2]["joint"]["up"] = 0
    score = paired_support(data, "positive")
    assert score["counts"]["interaction"] == 0
    assert score["lost_baseline"]["joint"] == 1
    assert score["union_lost"] == 1 and score["joint_only"] == 2
    assert score["joint_lost_vs_p0"] == 2 and score["joint_lost_vs_p1"] == 1
    up = paired_support(data, "up")
    assert up["union_lost"] == 2 and up["counts"]["interaction"] == -1
    assert up["patterns"]["0010"] == 1


def test_bad_denominators_and_missing_values_are_not_zeros():
    one = row(0, "0011")
    with pytest.raises(ValueError, match="Duplicate"):
        paired_support([one, one], "up")
    one["joint"]["positive"] = float("nan")
    with pytest.raises(ValueError, match="invalid"):
        paired_support([one], "positive")
    with pytest.raises(ValueError, match="finite"):
        effects(dict(full=1, p0=0, p1=1))
    with pytest.raises(ValueError, match="finite"):
        effects(dict(full=1, p0=0, p1=1, joint=float("inf")))


def test_conditional_changes_differ_between_arms():
    result = effects(dict(full=8, p0=11, p1=9, joint=10))
    assert result["p0"] == 3 and result["p1"] == 1
    assert result["p1_after_p0"] == -1 and result["p0_after_p1"] == 1
    assert result["joint_gain"] == 2 and result["interaction"] == -2


def test_only_multiple_shortlisted_candidates_compete_and_ids_survive_filtering():
    pre = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 0]], bool)
    iou = np.array([[0.1, 0.5, 0], [0.9, 0.4, 0], [0.7, 0.6, 0]])
    fg = np.array([True, True, False])
    ids = [0, 2, 5]
    # A shared geometric position is insufficient to cause a contest at anchor 0.
    out = contests(pre, iou, fg, np.array([0, 2, 99]), ids)
    assert len(out) == 1 and out[0]["anchor"] == 1
    assert out[0]["entrants"] == out[0]["lost"] == [0, 2]
    assert out[0]["winner"] == 5 and not out[0]["winner_shortlisted"]
    with pytest.raises(ValueError, match="Sole"):
        contests(pre, iou, fg, np.array([1, 2, 0]), ids)
    with pytest.raises(ValueError, match="overlap"):
        contests(pre, iou, fg, np.array([0, 0, 0]), ids)


def test_tie_and_empty_image_and_bad_owner():
    pre, quality = np.ones((2, 1), bool), np.array([[0.25], [0.25]])
    fg = np.array([True])
    assert contests(pre, quality, fg, np.array([0]), [3, 9])[0]["lost"] == [9]
    with pytest.raises(ValueError, match="range"):
        contests(pre, quality, fg, np.array([-1]), [3, 9])
    with pytest.raises(ValueError, match="union"):
        contests(pre, quality, ~fg, np.array([0]), [3, 9])
    assert contests(pre[:0], quality[:0], ~fg, np.array([0]), []) == []


def test_gradient_conflict_uses_window_sum_with_a_strict_projection_threshold():
    road = torch.tensor([2.0, 0.0])
    added = torch.tensor([[-4.0, 0.0], [2.0, 2.0]]).sum(0)
    result = source_conflict(road, added)
    assert result["negative"] and not result["strong"] and result["projection"] == -1
    assert result["cosine"] == pytest.approx(-(0.5**0.5))
    assert source_conflict(road, torch.tensor([-3.0, 1.0]))["strong"]
    assert source_conflict(road, None)["status"] == "absent"
    assert source_conflict(road, torch.zeros_like(road))["status"] == "zero"
    assert source_conflict(road, torch.tensor([float("nan"), 1.0]))["status"] == "nonfinite"


def test_vector_interaction_is_distinct_from_opposing_increments():
    baseline = torch.tensor([10.0, 0.0])
    vectors = dict(
        full=baseline,
        p0=baseline + torch.tensor([2.0, 0.0]),
        p1=baseline - torch.tensor([1.0, 0.0]),
        joint=baseline + torch.tensor([1.0, 0.0]),
    )
    direct = gradient_effects(vectors)
    assert direct["cosine"] == -1 and direct["residual"] == 0
    clipped = gradient_effects(dict(vectors, joint=torch.tensor([11.0, 3.0])))
    assert clipped["residual"] == 3 and clipped["relative_residual"] == 1
    empty = gradient_effects(dict.fromkeys(ARMS, baseline))
    assert empty["status"] == "zero" and empty["relative_residual"] is None
    assert gradient_effects(dict(vectors, p0=None))["status"] == "unavailable"
    with pytest.raises(ValueError, match="shapes"):
        gradient_effects(dict(vectors, p1=torch.ones(3)))
