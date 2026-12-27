"""Hand-constructed geometry, stable associations and unequal recording sizes."""

import pytest
from _sequence_boundary import describe, errors, match, positive_errors


def test_separate_size_from_translation_and_preserve_unclipped_edges():
    gt = [10, 5, 30, 45]
    assert errors(gt, [5, -3, 35, 45]) == pytest.approx(
        dict(width=1.5, above=0.2, left=0.25, right=0.25, below=0, cx=0, cy=-0.1)
    )
    moved = errors(gt, [12, 1, 32, 41])
    assert (moved["width"], moved["above"], moved["below"]) == (1, 0.1, -0.1)
    assert moved["cx"] == 0.1 and moved["cy"] == -0.1
    assert errors([2, 1, 6, 9], [1, -0.6, 7, 9]) == pytest.approx(errors(gt, [5, -3, 35, 45]))


def test_median_per_target_before_sequence_weighting():
    gt = [0, 0, 10, 10]
    points = [
        dict(anchor=i, stride=s, soft=0.1, decoded=[0, 0, w, 10])
        for i, (s, w) in enumerate([(8, 1), (16, 5), (16, 25), (16, 90)])
    ]
    assert positive_errors(gt, points, 16)["width"] == 2.5
    assert positive_errors(gt, points)["width"] == 1.5
    assert positive_errors(gt, points, 32) is None and positive_errors(gt, []) is None
    with pytest.raises(ValueError, match="Duplicate"):
        positive_errors(gt, points + points[:1])
    with pytest.raises(ValueError, match="positive"):
        positive_errors(gt, [dict(points[0], soft=0)])


def test_confidence_priority_class_gate_iou_boundary_and_no_reuse():
    targets = [dict(box=[0, 0, 10, 10], class_id=c) for c in (3, 6, 6)]
    detections = [
        [0, 0, 10, 10, 0.8, 6], [0, 0, 5, 10, 0.9, 6],
        [0, 0, 4, 10, 0.9, 3], [0, 5, 10, 5, 1.0, 3],
    ]
    assert match(targets, detections, 0.5) == {1: 1, 2: 0}
    assert match(targets, detections, 0.3) == {0: 2, 1: 1, 2: 0}
    assert match(targets, detections, 0.7) == {1: 0}
    assert match(targets, [], 0.5) == {}
    assert match(targets, [detections[0]] * 2, 0.5) == {1: 0, 2: 1}


@pytest.mark.parametrize("metric,values", [
    ("width", [1.5, 1.2, 1.7, 1.0, 0.8, None]),
    ("above", [0.2, 0.1, 0.3, 0, -0.1, None]),
])
def test_dense_clip_cannot_count_as_three_independent_votes(metric, values):
    rows = [
        dict(image="frame" + g, raw_id=i, group=g, prefix=g if g == "a" else "rest", **{metric: x})
        for i, (g, x) in enumerate(zip("aaabcd", values, strict=True))
    ]
    result = describe(rows, metric)
    assert (result["total"], result["valid"], result["missing"]) == (6, 5, 1)
    assert (result["positive"], result["clear"], result["severe"]) == (3, 3, 2)
    assert (result["groups"], result["supported"], result["groups_positive"]) == (4, 3, 1)
    assert result["group_median"] == values[3] and result["median"] == values[1]
    assert result["equal_rate"] == pytest.approx(1 / 3)
    assert (result["lower"], result["upper"]) == (0.5, 4 / 6)
    assert describe(rows, metric, "prefix")["equal_rate"] == 0.5
    assert describe(rows[-1:], metric)["median"] is None
    assert describe([], metric)["lower"] is None
    with pytest.raises(ValueError, match="Repeated"):
        describe(rows + rows[:1], metric)


@pytest.mark.parametrize("bad", [[0, 1, 3, 1], [1, 2, 0, 3], [0, 0, 1, float("nan")]])
def test_invalid_edges_cannot_create_ratios(bad):
    with pytest.raises(ValueError, match="box"):
        errors([0, 0, 1, 1], bad)
    with pytest.raises(ValueError, match="box"):
        errors(bad, [0, 0, 1, 1])
