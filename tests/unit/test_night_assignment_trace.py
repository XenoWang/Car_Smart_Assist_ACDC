"""Hand-built TAL cases. All anchors are local to a single synthetic image."""

import json
import math

import numpy as np
import pytest
from _night_assignment_trace import trace_target


BOX = [0, 256, 64, 320]
QUARTER = [16, 272, 48, 304]  # Same center and aspect, one quarter the area.


def _case(n):
    return dict(
        xy=[[4 + 8 * (i % 8), 260 + 8 * (i // 8)] for i in range(n)],
        strides=[8] * n,
        decoded=[BOX] * n,
        box=BOX,
        prob=[0.25] * n,
        metric=[0.5] * n,
        overlap=[1.0] * n,
        pre=[False] * n,
        fg=[False] * n,
        owned=[False] * n,
        soft=[0.0] * n,
        bce=[0.0] * n,
        grad=[1.0] * n,
        topk=1,
    )


def test_post_conflict_peaks_are_independent_and_cross_level():
    # The highest metric loses a conflict to a different GT of the same
    # class. Among winners, anchor 1 has the best q and anchor 2 the best m.
    # eps equals max m here, so their scores are exactly 1/4 and 1/2.
    data = _case(4)
    data.update(
        xy=[[4, 260], [24, 280], [16, 304], [40, 280]],
        strides=[8, 16, 32, 16],
        decoded=[BOX, BOX, QUARTER, QUARTER],
        prob=[1.0, 2**-28, 0.25, 2**-6],
        metric=[1.0, 2**-14, 2**-13, 2**-15],
        overlap=[1.0, 1.0, 0.25, 0.25],
        pre=[True, True, True, False],
        fg=[True, True, True, False],
        owned=[False, True, True, False],
        soft=[0.75, 0.25, 0.5, 0.0],
        bce=[0.75, 0.25, 0.5, 0.0],
        grad=[1.0, -2., -3., 4.],
        topk=3,
        eps=2**-13,
    )
    result = trace_target(**data)
    json.dumps(result, allow_nan=False)
    assert result["max_metric_anchors"] == [2] and result["max_metric"] == 2**-13
    assert result["max_q_anchors"] == [1] and result["max_q"] == 1
    assert result["cutoff"] == 2**-14
    lost, best_q, best_m, bg = result["points"]
    assert lost["pre"] and not lost["owned"] and lost["reason"] is None
    assert lost["soft"] == 0.75 and lost["soft_expected"] is None
    assert best_q["metric_ratio"] == best_m["soft_expected"] == 0.5
    assert best_m["q_ratio"] == best_q["soft_expected"] == 0.25
    assert best_m["grad"] == -3 and best_m["stride"] == 32
    assert bg["higher"] == 3 and bg["tied"] == 1 and bg["reason"] == "topk"


def test_equal_metrics_follow_observed_tie_and_global_conflict_winner():
    data = _case(3)
    data.update(
        pre=[False, True, False],
        fg=[False, True, True],
        owned=[False, False, True],
        soft=[0.0, 0.0, 1.0],
        bce=[0.0, 0.0, 1.0],
    )
    bg, lost, gained = trace_target(**data)["points"]
    assert (bg["higher"], bg["tied"], bg["reason"]) == (0, 3, "tie")
    assert lost["reason"] is None and gained["reason"] is None
    assert gained["owned"] and not gained["pre"] and gained["soft"] == 1


def test_geometry_terms_and_zero_metric_causes():
    data = _case(5)
    # 32 px displacement gives IoU 1/3 and center penalty 32²/(96²+64²).
    shifted = 1 / 3 - 1 / 13
    # Concentric half-width box: only the aspect term is nonzero.
    v = (2 * math.atan(1 / 3) / math.pi) ** 2
    penalty = v * v / (0.5 + v)
    narrow = 0.5 - penalty
    data.update(
        decoded=[BOX, [32, 256, 96, 320], [16, 256, 48, 320], [64, 256, 128, 320], BOX],
        overlap=[1.0, shifted, narrow, 0.0, 1.0],
        prob=[0.25, 0.25, 0.25, 0.99, 0.0],
        metric=[0.5, shifted**6 / 2, narrow**6 / 2, 0.0, 0.0],
        pre=[True, False, False, False, False],
        fg=[True, False, False, False, False],
    )
    result = trace_target(**data)
    assert result["max_q"] is result["max_metric"] is None
    assert result["max_q_anchors"] == result["max_metric_anchors"] == []
    _, move, thin, disjoint, no_prob = result["points"]
    assert move["center_penalty"] == pytest.approx(1 / 13)
    assert move["iou"] == pytest.approx(1 / 3)
    assert thin["aspect_penalty"] == pytest.approx(penalty)
    assert thin["center_penalty"] == 0
    assert disjoint["ciou"] < 0 and disjoint["q"] == 0 and disjoint["reason"] == "zero_q"
    assert no_prob["reason"] == "zero_p"


def test_zero_ties_may_be_consumed_outside_or_selected_inside():
    data = _case(2)
    data.update(
        xy=[[0, 280], [24, 280]],
        strides=[16, 16],
        prob=[1.0, 0.0],
        metric=[0.0, 0.0],
        overlap=[0.0, 1.0],
    )
    edge, inner = trace_target(**data)["points"]
    assert not edge["inside"] and edge["reason"] == "outside"
    assert edge["q"] is None and edge["ciou"] == pytest.approx(1)
    assert inner["tied"] == 2 and not inner["pre"]
    data.update(pre=[False, True], fg=[False, True], owned=[False, True])
    chosen = trace_target(**data)["points"][1]
    assert chosen["soft_expected"] == 0 and chosen["metric_ratio"] is None
    assert chosen["reason"] is None


@pytest.mark.parametrize("threshold, expected", [(0.5, 11), (0.49, 10)])
def test_background_watchlist_is_distinct_from_assignment_topk(threshold, expected):
    data = _case(16)
    data.update(
        xy=[[88 + 16 * i, 280] for i in range(12)] + [[88, 252], [88, 900], [92, 268], [104, 264]],
        strides=[16] * 14 + [8, 16],
        prob=[0.7] * 9 + [threshold, 0.1, 0.2, 0.9, 1.0, 1.0, 1.0],
        metric=[0.0] * 16,
        overlap=[0.0] * 16,
        fg=[False] * 15 + [True],
    )
    points = trace_target(**data)["points"]
    assert len(points) == expected
    assert [p["anchor"] for p in points] == list(range(expected - 1)) + [12]
    assert all(p["reason"] == "outside" for p in points)


def test_positive_target_can_round_to_zero_without_losing_ownership():
    data = _case(2)
    data.update(
        prob=[1.0, 2**-52],
        metric=[1.0, 2**-26],
        pre=[True, True],
        fg=[True, True],
        owned=[True, True],
        soft=[1.0, 2**-26],
        bce=[1.0, 0.0],
        grad=[0.0, 0.0],
        topk=2,
    )
    result = trace_target(**data)
    assert result["max_q_anchors"] == [0, 1]
    rounded = result["points"][1]
    assert rounded["owned"] and rounded["soft"] > 0 and rounded["bce"] == 0
    assert rounded["reason"] is None


def test_alignment_underflow_is_distinct_from_zero_quality_or_zero_probability():
    # A concentric square with side 1/64 has area ratio 2^-24. The
    # alignment 2^-6 * (2^-24)^6 is half the least FP32 subnormal.
    data = _case(2)
    data.update(
        decoded=[BOX, [32 - 1/128, 288 - 1/128, 32 + 1/128, 288 + 1/128]],
        prob=[0.25, 2**-12],
        overlap=[1.0, 2**-24],
        metric=[0.5, 0.0],
        pre=[True, False],
        fg=[True, False],
    )
    point = trace_target(**data)["points"][1]
    assert point["p"] > 0 and point["q"] > 0 and point["reason"] == "zero_metric"
    data["metric"][1] = 1e-30
    with pytest.raises(ValueError, match="Alignment"):
        trace_target(**data)


@pytest.mark.parametrize(
    "wrong, message",
    [
        (dict(xy=[[4, 260]]), "Misaligned"),
        (dict(strides=[16, 4]), "strides"),
        (dict(overlap=[np.nan, 1.0]), "Non-finite"),
        (dict(decoded=[BOX, [2, 3, 1, 5]]), "xyxy"),
        (dict(prob=[1.0, 1.1]), "Score"),
        (dict(pre=[1, 0]), "mask"),
        (dict(grad=[1.0, -1.0]), "foreground"),
        (dict(fg=[False, False]), "foreground"),
        (dict(overlap=[1.0, 0.8]), "CIoU"),
        (dict(metric=[1.0, 0.25]), "Alignment"),
        (dict(xy=[[4, 260], [64, 260]]), "Unmasked"),
        (dict(pre=[False, False]), "top-k"),
        (dict(pre=[False, True], fg=[True, True]), "top-k"),
        (dict(topk=3), "top-k"),
        (dict(eps=0), "epsilon"),
        (dict(soft=[0.5, 0.0], bce=[0.5, 0.0]), "soft score"),
        (dict(bce=[0.999, 0.0]), "BCE"),
    ],
)
def test_inconsistent_capture_rejected(wrong, message):
    data = _case(2)
    data.update(
        prob=[1.0, 0.25], metric=[1.0, 0.5], pre=[True, False], fg=[True, False],
        owned=[True, False], soft=[1.0, 0.0], bce=[1.0, 0.0],
    )
    with pytest.raises(ValueError, match=message):
        trace_target(**(data | wrong))
