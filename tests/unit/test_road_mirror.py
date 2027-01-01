"""Analytic mirror-window examples. The 960 x 640 crop spans [192,768) x [128,512)."""

import json

import numpy as np
import pytest

from _road_mirror import ARMS, project, select


def rows(*items):
    a = np.array(items, np.float32).reshape(-1, 6)
    a.setflags(write=False)
    return a


def support(mean, full="match", local="match", votes=0):
    return dict(mean=mean, views=dict(base=dict(status=full), local=dict(status=local)), votes=votes)


def check(arm, base, crop, q, expected, origins):
    out, audit = select(arm, 960, 640, base, crop, q)
    np.testing.assert_array_equal(out, expected, strict=True)
    assert not np.shares_memory(out, base) and not np.shares_memory(out, crop)
    assert audit["origins"] == origins
    rejected = audit["rejected"]
    assert all(tag == "mirror_local" for tag, _, _ in rejected)
    used = [i for tag, i in origins if tag == "mirror_local"]
    assert sorted(used + [i for _, i, _ in rejected]) == list(range(len(crop)))
    json.dumps(audit, allow_nan=False)
    return {i: reason for _, i, reason in rejected}


def test_both_camera_origins_fractional_endpoints_and_clipping():
    crop = rows([1.25, 2.5, 41, 22, .75, 8], [0, 0, 1228, 614, .5, 0])
    np.testing.assert_array_equal(project(2048, 1024, crop),
                                  rows([1597, 207.5, 1636.75, 227, .75, 8],
                                       [410, 205, 1638, 819, .5, 0]), strict=True)
    # Use the full image width, not width minus one or the padded detector canvas.
    np.testing.assert_array_equal(project(1920, 1080, rows([100, 10, 200, 40, .6, 8])),
                                  rows([1336, 226, 1436, 256, .6, 8]), strict=True)
    # The tiny offset is strictly positive in crop coordinates, but maps
    # to the right window edge at the native detector's FP32 precision.
    d = rows([2.**-15, 10, 16, 20, .7, 8])
    out, audit = select("T", 2048, 1024, rows(), d, {})
    assert not len(out) and audit["rejected"] == [["mirror_local", 0, "edge"]]


@pytest.mark.parametrize("arm", ARMS)
def test_empty_and_non_obstacle_rows_need_no_support(arm):
    assert ARMS == tuple("LSQTB")
    check(arm, rows(), rows(), None, rows(), [])
    crop = rows([0, 1, 2, 3, .95, 8], [4, 0, 6, 7, .9, 8],
                [570, 10, 576, 20, .85, 8], [20, 380, 30, 384, .8, 8],
                [10, 11, 10, 17, .7, 8], [10, 10, 17, 15, .6, 2])
    assert check(arm, rows(), crop, None, rows(), []) == {
        0: "edge", 1: "edge", 2: "edge", 3: "edge", 4: "degenerate", 5: "class"}


@pytest.mark.parametrize("arm,winner", [("L", 0), ("S", 1), ("Q", 2), ("T", 2), ("B", 1)])
def test_area_and_two_view_filter_precede_conflicts(arm, winner):
    # These three boxes compete for the same location. The first has area
    # exactly 256, the second 255. A high-quality third lacks a local match.
    crop = rows([10, 10, 26, 26, .95, 8], [22, 11, 39, 26, .8, 8], [24, 10, 34, 22, .7, 8])
    native = rows([742, 138, 758, 154, .95, 8], [729, 139, 746, 154, .8, 8],
                  [734, 138, 744, 150, .7, 8])
    q = {0: support(.3), 1: support(.01), 2: support(.4, local="missing", votes=1)}
    rejected = check(arm, rows(), crop, q, native[[winner]], [["mirror_local", winner]])
    if arm in "STB":
        assert rejected[0] == "area"
    if arm == "B":
        assert rejected[2] == "support"  # Candidate 1 has zero passing votes but two raw matches.


def test_both_views_must_match_and_area_is_in_reference_pixels():
    # A 32 x 20 native obstacle has reference area 160 at long side 1920.
    d = rows([10, 20, 42, 40, .7, 8])
    expected = rows([1494, 236, 1526, 256, .7, 8])
    for a, b in (("missing", "match"), ("match", "outside"), ("outside", "missing")):
        out, audit = select("B", 1920, 1080, rows(), d, {0: support(.5, a, b)})
        assert not len(out) and audit["rejected"] == [["mirror_local", 0, "support"]]
    out, _ = select("B", 1920, 1080, rows(), d, {0: support(.001)})
    np.testing.assert_array_equal(out, expected, strict=True)


def test_contact_with_original_or_new_and_full_score_order():
    # In native x, base [700,710] blocks touching [710,720].
    # [710.5,720] is independent and blocks [720,729] by edge contact.
    base = rows([700, 138, 710, 148, .75, 8], [738, 138, 748, 148, .65, 1])
    crop = rows([48, 10, 58, 20, .99, 8], [48, 10, 57.5, 20, .75, 8],
                [39, 10, 48, 20, .95, 8], [20, 10, 30, 20, .9, 8])
    q = {0: support(1), 1: support(.8), 2: support(.1), 3: support(.5)}
    expected = rows([738, 138, 748, 148, .9, 8], base[0], [710.5, 138, 720, 148, .75, 8], base[1])
    rejected = check("T", base, crop, q, expected,
                     [["mirror_local", 3], ["base", 0], ["mirror_local", 1], ["base", 1]])
    assert rejected == {0: "base_contact", 2: "new_contact"}


def test_ties_use_original_score_then_index_and_do_not_reorder_other_tied_outputs():
    crop = rows([3, 3, 8, 9, .6, 8], [5, 3, 10, 9, .7, 8],
                [7, 3, 12, 9, .7, 8], [32, 3, 40, 9, .7, 8])
    q = {i: support(.4 if i != 3 else .9) for i in range(4)}
    check("Q", rows(), crop, q, rows([758, 131, 763, 137, .7, 8],
                                     [728, 131, 736, 137, .7, 8]),
          [["mirror_local", 1], ["mirror_local", 3]])


def test_only_residual_capacity_is_available():
    base = rows(*([i, 0, i+1, 1, .5, 8] for i in range(100)))
    crop = rows([10, 10, 20, 20, .9, 8], [40, 10, 50, 20, .6, 8])
    q = {0: support(.2), 1: support(.3)}
    original = [["base", i] for i in range(100)]
    assert check("T", base, crop, q, base, original) == {0: "capacity", 1: "capacity"}
    check("T", base[:-1], crop, q, rows([718, 138, 728, 148, .6, 8], *base[:-1]),
          [["mirror_local", 1], *original[:-1]])


def test_reject_bad_geometry_or_incomplete_evidence():
    d = rows([1, 1, 3, 3, .7, 8])
    for invalid in (rows([0, 0, 577, 2, .7, 8]), d.astype(float), rows([1, 1, 2, 3, np.nan, 8])):
        with pytest.raises(ValueError):
            project(960, 640, invalid)
    with pytest.raises(ValueError):
        select("M", 960, 640, rows(), d)
    with pytest.raises(ValueError):
        select("L", 960, 640, rows([1, 1, 3, 3, .5, 8], d[0]), d)
    for bad in (None, {}, {1: support(.5)}, {0: support(True)}, {0: support(np.nan)},
                {0: support(-.1)}, {0: support(1.1)}, {0: {"mean": .5}},
                {0: support(.2, local="ambiguous")}):
        with pytest.raises(ValueError):
            select("B", 960, 640, rows(), d, bad)
