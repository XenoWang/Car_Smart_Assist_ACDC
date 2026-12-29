"""Hand-labeled pixels and analytic areas for the multi-site obstacle census."""

import json

import numpy as np
import pytest

from _road_site_pairs import classify, instance_map, select


def scene(*boxes):
    semantic = np.ones((20, 24), np.uint8)
    instances = np.zeros_like(semantic, dtype=np.int32)
    targets = []
    for index, (x, y, r, b) in enumerate(boxes):
        semantic[y:b, x:r] = 2
        instances[y:b, x:r] = 8007 - 1001 * index
        targets.append(dict(class_id=8, box=[x, y, r, b]))
    return semantic, instances, targets


def test_sparse_instance_extents_map_to_true_label_order():
    s, labels, targets = scene((4, 4, 12, 12), (15, 6, 18, 9))
    labels[0, 0] = 8007  # Same code on a road pixel cannot expand the extent.
    s[5, 5] = 255
    owner = instance_map(s, labels, targets)
    assert owner.shape == s.shape and owner.dtype == np.int32
    assert owner[0, 0] == owner[5, 5] == owner[12, 11] == -1
    assert owner[4, 4] == owner[11, 11] == 0 and owner[8, 17] == 1
    assert (owner == 0).sum() == 63 and (owner == 1).sum() == 9
    swapped = instance_map(s, labels, targets[::-1])
    assert swapped[4, 4] == 1 and swapped[6, 15] == 0
    for bad in (targets[:1], targets + targets[:1], targets + [dict(class_id=8, box=[0, 0, 1, 1])]):
        with pytest.raises(ValueError):
            instance_map(s, labels, bad)
    labels[4, 4] = 999
    with pytest.raises(ValueError):
        instance_map(s, labels, targets)


def test_unthresholded_score_and_geometry_choices_use_original_indices():
    s, labels, targets = scene((4, 4, 12, 12))
    s[5, 5] = 1
    owner = instance_map(s, labels, targets)
    boxes = np.array([
        [4, 4, 8, 8], [4, 4, 8, 12], [4, 4, 12, 12], [4, 4, 6, 6],
        [4, 4, 9, 10], [4, 4, 12, 12], [0, 4, 8, 8], [0, 4, 7, 8],
        [2, 4, 8, 10], [12, 12, 12, 12], [5, 5, 6, 6], [4, 4, 12, 12],
    ], np.float32)
    scores = np.array([.20, .10, .05, .20, .01, .99, .04, .90, .90, .99, .99, .10])
    winners = np.full(len(boxes), 8)
    winners[5] = 2
    strides = [8, 16, 8, 16, 8, 32, 32, 8, 8, 8, 8, 8]
    boxes.setflags(write=False)
    args = (winners, strides, targets, s, owner, (0, 0, 24, 20))
    row, = select(boxes, scores, *args)
    json.dumps(row, allow_nan=False)
    # GT area 64. #1 has IoU exactly 1/2. #6 covers 16/32, #7 only
    # 12/28, #8 exceeds 32 pixels, #10 has no foreground. #4 has IoU 30/64.
    assert (row["gt"], row["visibility"]) == (0, "full")
    assert (row["complete_count"], row["fragment_count"]) == (3, 4)
    assert (row["complete"], row["fragment"]) == (1, 0)
    assert row["levels"] == {
        "8": {"complete": 11, "fragment": 0},
        "16": {"complete": 1, "fragment": 3},
        "32": {"complete": None, "fragment": 6},
    }
    assert (row["geom_complete"], row["geom_fragment"]) == (2, 4)
    scores[2] = .80  # Reverse the ordering. Both roles must still be recorded.
    revised, = select(boxes, scores, *args)
    assert (revised["complete"], revised["fragment"]) == (2, 0)
    assert (revised["geom_complete"], revised["geom_fragment"]) == (2, 4)


def test_cropped_touching_predictions_and_partial_targets_are_not_complete_pairs():
    s, labels, targets = scene((4, 4, 12, 12), (16, 8, 20, 11), (18, 13, 21, 16), (2, 15, 4, 17))
    owners = instance_map(s, labels, targets)
    b = [[2, 4, 12, 12], [2, 4, 6, 8], [16, 8, 17, 11], [2, 15, 4, 17], [4, 4, 8, 8]]
    result = select(b, [.9] * 5, [8] * 5, [8] * 5, targets, s, owners, (2, 2, 18, 18))
    assert [(r["gt"], r["visibility"], r["complete"], r["fragment"]) for r in result] == [
        (0, "full", None, 4), (1, "partial", None, None), (2, "outside", None, None), (3, "full", None, None)
    ]
    assert all(r["levels"]["8"]["fragment"] is None for r in result[1:])
    assert result[0]["complete_count"] == 0 and result[0]["fragment_count"] == 1


def test_mixed_foreground_and_half_open_pixel_centres():
    s, labels, targets = scene((4, 4, 12, 12), (11, 4, 15, 8))
    owner = instance_map(s, labels, targets)
    mixed = [9, 4, 13, 6]
    first = [9.5, 4.5, 11.5, 6.5]  # x=9,10 only. The second object starts at x=11.
    assert classify(first, targets, s, owner) == ("fragment", 0)
    assert classify(mixed, targets, s, owner) == ("other", None)
    assert classify([11, 4, 13, 6, .75, 8], targets, s, owner) == ("fragment", 1)
    rows = select([mixed, first], [.99, .1], [8, 8], [8, 8], targets, s, owner, (0, 0, 24, 20))
    assert [r["fragment"] for r in rows] == [1, None]


def test_road_requires_nonempty_all_road_pixels_and_no_geometric_overlap():
    s, labels, targets = scene((4, 4, 12, 12))
    owners = instance_map(s, labels, targets)
    assert classify([0, 0, 4, 4], targets, s, owners) == ("road", None)
    # Positive subpixel overlap even though no foreground center is sampled.
    assert classify([3, 3, 4.25, 4.25], targets, s, owners) == ("other", None)
    assert classify([1, 1, 1.5, 2], targets, s, owners) == ("other", None)
    assert classify([4, 4, 8, 12], targets, s, owners) == ("other", None)
    s[2, 2] = 255
    assert classify([0, 0, 4, 4], targets, s, owners) == ("other", None)
    s, labels, targets = scene()
    owners = instance_map(s, labels, targets)
    assert classify([2, 2, 3, 3], targets, s, owners) == ("road", None)
    assert select(np.empty((0, 4)), [], [], [], targets, s, owners, (0, 0, 24, 20)) == []


@pytest.mark.parametrize("change", [
    dict(scores=[]), dict(scores=[np.nan]), dict(strides=[4]), dict(winners=[9]),
    dict(boxes=[[2, 2, 1, 3]]), dict(bounds=(1, 1, 9, 9)), dict(bounds=(4, 0, 4, 5)),
])
def test_reject_invalid_alignment_or_out_of_view_boxes(change):
    s, labels, targets = scene()
    args = dict(boxes=[[0, 0, 1, 1]], scores=[.1], winners=[8], strides=[8], targets=targets,
                semantic=s, owners=instance_map(s, labels, targets), bounds=(0, 0, 24, 20))
    with pytest.raises(ValueError):
        select(**(args | change))
