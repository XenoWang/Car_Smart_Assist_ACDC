"""Hand-computed overlaps and votes on already mapped, synthetic native pixels."""

import json

import numpy as np
import pytest

from _road_evidence import evidence, prepare


QUERY = [10, 10, 20, 20]


def sample(*rows, bounds=None):
    raw = np.zeros((13, len(rows)), np.float32)
    boxes = np.empty((len(rows), 4), np.float64)
    for i, (box, obstacle, car) in enumerate(rows):
        boxes[i] = box
        raw[12, i], raw[4, i] = obstacle, car
    raw.setflags(write=False)
    boxes.setflags(write=False)
    return prepare(raw, boxes, bounds)


def test_preserve_original_anchor_and_one_vote_per_other_observable_view():
    # First two lose the maximum-class decision, including a class tie.
    # Next area 49 misses the IoU cut. The area 50 hypothesis beats a
    # perfect match by anchor number on their exact confidence tie.
    high = sample((QUERY, .875, 1.), (QUERY, 1., 1.),
                  ([10, 10, 17, 17], .875, 0), ([10, 10, 15, 20], .75, 0),
                  (QUERY, .75, 0), (QUERY, .625, 0))
    pools = dict(self_view=sample((QUERY, 1., 0)), high=high,
                 weak=sample((QUERY, .125, 0)), empty=sample(),
                 crop=sample((QUERY, .5, 0), bounds=(9, 9, 21, 21)),
                 partial=sample(([11, 10, 20, 20], 1., 0), bounds=(10, 9, 21, 21)))
    result = evidence(QUERY, "self_view", pools, .5)
    # Two votes, four observable views, one sub-threshold contribution.
    assert result == dict(mean=.34375, votes=2, available=4, views=dict(
        high=dict(status="match", anchor=3, score=.75, iou=.5),
        weak=dict(status="match", anchor=0, score=.125, iou=1.),
        empty=dict(status="missing", anchor=None, score=0., iou=None),
        crop=dict(status="match", anchor=0, score=.5, iou=1.),
        partial=dict(status="outside", anchor=None, score=None, iou=None)))
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_crop_edges_are_strict_for_both_queries_and_proposals():
    # Each touched edge would yield IoU 100/110 if admitted. A zero-width
    # box and one touching only the query's right side cannot contribute.
    pool = sample(([9, 10, 20, 20], 1., 0), ([10, 9, 20, 20], 1., 0),
                  ([10, 10, 21, 20], 1., 0), ([10, 10, 20, 21], 1., 0),
                  ([15, 10, 15, 20], 1., 0), ([20, 10, 20.5, 20], 1., 0),
                  bounds=(9, 9, 21, 21))
    pools = dict(base=sample(), window=pool)
    observed = evidence(QUERY, "base", pools, .5)
    assert observed["available"] == 1 and observed["mean"] == observed["votes"] == 0
    assert observed["views"]["window"]["status"] == "missing"
    for box in ([9, 10, 20, 20], [10, 9, 20, 20], [10, 10, 21, 20],
                [10, 10, 20, 21], [0, 0, 1, 1]):
        assert evidence(box, "base", pools, .5) == dict(
            available=0, votes=0, mean=0., views=dict(
                window=dict(status="outside", anchor=None, score=None, iou=None)))


def test_full_frame_border_and_fp32_threshold_rounding():
    raw = np.zeros((13, 1), np.float32)
    raw[12, 0] = .5
    mapped = np.array([[0, 0, 5, 5]], np.float32)
    pools = dict(src=sample(), full=prepare(raw, mapped, None))
    raw[12, 0] = 0
    mapped.fill(0)
    # .5 + 2**-26 rounds to .5 in FP32, while .5 + 2**-24 is the next float.
    assert evidence([0, 0, 5, 5], "src", pools, .5 + 2**-26)["votes"] == 1
    assert evidence([0, 0, 5, 5], "src", pools, .5 + 2**-24)["votes"] == 0


def test_bad_alignment_nonfinite_data_and_unknown_origin_are_not_silent_negatives():
    raw = np.zeros((13, 1), np.float32)
    native = np.array([QUERY], np.float64)
    for invalid in (raw[:12], raw.astype(np.float16), raw.repeat(2, axis=1)):
        with pytest.raises(ValueError):
            prepare(invalid, native, None)
    for value in (np.nan, np.inf, 1.01, -.01):
        corrupt = raw.copy()
        corrupt[12] = value
        with pytest.raises(ValueError):
            prepare(corrupt, native, None)
    for box in ([1, 2, 0, 3], [0, 1, np.inf, 2], [0, 1, 4, np.nan]):
        with pytest.raises(ValueError):
            prepare(raw, np.array([box], np.float64), None)
        with pytest.raises(ValueError):
            prepare(raw, native, box)
        with pytest.raises(ValueError):
            evidence(box, "source", {"source": sample()}, .5)
    with pytest.raises(ValueError):
        evidence(QUERY, "other", {"source": sample()}, .5)
    for cutoff in (0., 1.1, True, np.nan, np.inf):
        with pytest.raises(ValueError):
            evidence(QUERY, "source", {"source": sample()}, cutoff)
