"""Hand-computed frozen view boundaries, provenance and collision controls."""

import json

import numpy as np
import pytest

from _road_views import ARMS, fuse, window
from car_smart_assist.perception.detection_candidate_trace import match_targets, score_eligible


def rows(*values):
    return np.array(values, dtype=np.float32).reshape(-1, 6)


def test_native_windows_and_rounded_local_translation():
    assert ARMS == tuple("ABCDEF")
    assert window(1920, 1080) == (384, 216, 1536, 864)
    assert window(2048, 1024) == (410, 205, 1638, 819)
    # Rounding the width 1228.8 instead of the two endpoints gives 1229.
    crop = rows([1.25, 1.5, 1227.75, 613.5, .75, 8])
    out, audit = fuse("E", 2048, 1024, base=rows(), local=crop)
    np.testing.assert_array_equal(out, rows([411.25, 206.5, 1637.75, 818.5, .75, 8]), strict=True)
    assert audit["origins"] == [["local", 0]]
    assert not np.shares_memory(out, crop)
    np.testing.assert_array_equal(crop, rows([1.25, 1.5, 1227.75, 613.5, .75, 8]))


def test_single_views_are_unchanged_and_class_split_does_not_union_obstacles():
    base = rows([10, 20, 20, 30, .875, 8], [40, 40, 50, 50, .75, 7], [0, 2, 0, 5, .5, 0])
    large = rows([10, 20, 20, 30, 1, 5], [40, 40, 50, 50, .75, 8])
    for arm, label, expected in (("A", "base", base), ("B", "large", large)):
        out, audit = fuse(arm, 100, 100, base, large)
        np.testing.assert_array_equal(out, expected, strict=True)
        assert not np.shares_memory(out, expected)
        assert audit["origins"] == [[label, i] for i in range(len(expected))]
    out, audit = fuse("C", 100, 100, base, large)
    np.testing.assert_array_equal(out, rows(base[1], large[1], base[2]), strict=True)
    assert audit["origins"] == [["base", 1], ["large", 1], ["base", 2]]
    assert audit["filtered"] == [["base", 0], ["large", 0]]
    assert audit["conflicts"] == [[1, 1, 1.0]]
    assert audit["duplicates"] == []
    json.dumps(audit, allow_nan=False)


def test_local_duplicates_are_one_per_rejection_with_primary_precedence():
    # Two base boxes displaced by 4 pixels overlap at 6/14.
    # A box at x=31 overlaps them at 9/11 and 7/13, so report only 9/11.
    base = rows([30, 30, 40, 40, .75, 8], [34, 30, 44, 40, .625, 8])
    local = rows(
        [11, 10, 21, 20, .99, 8],
        [10, 10, 15, 20, .75, 8],  # exactly 1/2 against the first base box
        [10, 10, 20, 20, .875, 3],  # identical geometry, different class
    )
    out, audit = fuse("D", 100, 100, base=base, local=local)
    np.testing.assert_array_equal(out, rows([30, 30, 40, 40, .875, 3], base[0],
                                             [30, 30, 35, 40, .75, 8], base[1]), strict=True)
    assert audit["origins"] == [["local", 2], ["base", 0], ["local", 1], ["base", 1]]
    assert audit["duplicates"] == [[0, 0, 9 / 11]]
    assert audit["conflicts"] == [[0, 2, 1.0]]
    json.dumps(audit, allow_nan=False)


@pytest.mark.parametrize(("arm", "ids"), [("D", [0, 1, 2, 3]), ("E", [1]), ("F", [0, 3])])
def test_scope_and_area_use_original_scale_before_score_ties(arm, ids):
    # Half scale at reference long side 960 yields areas 1008, 9, 1024, 16.
    local = rows([1, 1, 64, 65, .75, 0], [80, 1, 86, 7, .75, 8],
                 [90, 1, 154, 65, .75, 6], [200, 1, 208, 9, .75, 7])
    native = rows([385, 217, 448, 281, .75, 0], [464, 217, 470, 223, .75, 8],
                  [474, 217, 538, 281, .75, 6], [584, 217, 592, 225, .75, 7])
    out, audit = fuse(arm, 1920, 1080, base=rows(), local=local)
    np.testing.assert_array_equal(out, native[ids], strict=True)
    assert audit["origins"] == [["local", i] for i in ids]
    assert audit["filtered"] == [["local", i] for i in range(4) if i not in ids]


def test_local_cut_edges_and_collapsed_boxes_are_excluded():
    local = rows([0, 1, 3, 2, .5, 8], [3, 0, 6, 2, .5, 8], [59, 1, 60, 3, .5, 8],
                 [3, 4, 5, 60, .5, 8], [2, 3, 2, 4, .5, 8], [.25, 5, 4, 59.75, .5, 8])
    out, audit = fuse("D", 100, 100, base=rows(), local=local)
    np.testing.assert_array_equal(out, rows([20.25, 25, 24, 79.75, .5, 8]))
    assert audit["edge"] == [["local", i] for i in range(4)]
    assert audit["degenerate"] == [["local", 4]]
    assert audit["origins"] == [["local", 5]]


def test_retaining_full_frame_box_does_not_reserve_its_match():
    # The double-width local box survives strict suppression, but both boxes meet the
    # inclusive matching threshold. Its higher score leaves the old box unpaired.
    gt = [dict(class_id=8, box=[30, 30, 40, 40])]
    base = rows([30, 30, 40, 40, .75, 8])
    local = rows([10, 10, 30, 20, .875, 8])
    merged, audit = fuse("E", 100, 100, base=base, local=local)
    assert audit["duplicates"] == [] and audit["origins"] == [["local", 0], ["base", 0]]
    valid = np.ones((100, 100), dtype=bool)
    eligible = score_eligible(merged, [8], valid)
    assert eligible.tolist() == [True, True]
    assert match_targets(gt, merged, eligible) == {0: 0}
    # The local center (40,35) is just outside the half-open GT patch.
    valid[35, 40] = False
    eligible = score_eligible(merged, [8], valid)
    assert eligible.tolist() == [False, True]
    assert match_targets(gt, merged, eligible) == {0: 1}


def test_full_frame_capacity_is_reserved_before_ranking_new_candidates():
    base = rows(*[[j, 0, j + 1, 1, .5, 0] for j in range(99)])
    local = rows([2, 2, 3, 3, .75, 8], [5, 6, 6, 7, 1, 8], [8, 9, 9, 10, 1, 8])
    out, audit = fuse("E", 100, 100, base=base, local=local)
    np.testing.assert_array_equal(out[1:], base)
    assert out[0].tolist() == [25, 26, 26, 27, 1, 8]
    assert audit["origins"] == [["local", 1]] + [["base", j] for j in range(99)]
    assert audit["capped"] == [["local", 2], ["local", 0]]


@pytest.mark.parametrize("arm", tuple("ABCDEF"))
def test_empty_six_column_output_is_preserved(arm):
    out, audit = fuse(arm, 100, 100, rows(), rows(), rows())
    np.testing.assert_array_equal(out, rows(), strict=True)
    assert not any(audit.values())


@pytest.mark.parametrize("bad", [
    None, np.zeros((1, 6)), rows().reshape(0), np.zeros((101, 6), np.float32),
    rows([1, 2, 3, 4, np.nan, 8]), rows([1, 2, 3, 4, .5, 1.5]),
    rows([1, 2, 3, 4, .5, 9]), rows([1, 2, 3, 4, -.5, 8]),
    rows([3, 2, 1, 4, .5, 8]), rows([1, 2, 61, 4, .5, 8]),
])
def test_invalid_secondary_view_cannot_silently_fall_back(bad):
    with pytest.raises(ValueError):
        fuse("E", 100, 100, base=rows(), local=bad)


def test_unknown_arm_bad_dimensions_and_missing_full_view():
    with pytest.raises(ValueError):
        fuse("other", 100, 100, rows(), rows(), rows())
    for dims in ((True, 100), (0, 100), (100, 1.1)):
        with pytest.raises(ValueError):
            window(*dims)
    with pytest.raises(ValueError):
        fuse("C", 100, 100, base=rows())
