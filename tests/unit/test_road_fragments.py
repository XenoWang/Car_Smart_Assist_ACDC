"""Hand-built E row identities and explicit neighboring-object counterexamples."""

import json

import numpy as np
import pytest

from _road_fragments import ARMS, suppress
from car_smart_assist.perception.detection_candidate_trace import match_targets


def rows(*values):
    return np.asarray(values, dtype=np.float32).reshape(-1, 6)


def run(arm, base, local=None):
    local = rows() if local is None else local
    base.setflags(write=False)
    local.setflags(write=False)
    out, audit = suppress(arm, 100, 100, base, local)
    assert out.dtype == np.float32 and out.shape == (len(audit["kept"]), 6)
    assert not np.shares_memory(out, base) and not np.shares_memory(out, local)
    assert len(audit["origins"]) == len(out)
    json.dumps(audit, allow_nan=False)
    return out, audit


@pytest.mark.parametrize("arm", tuple("ENGL"))
def test_empty_singleton_traffic_and_degenerate_rows_do_not_suppress(arm):
    assert ARMS == tuple("ENGL")
    empty, log = run(arm, rows())
    np.testing.assert_array_equal(empty, rows(), strict=True)
    assert log == dict(kept=[], origins=[], events=[])
    base = rows([30, 30, 40, 40, .75, 8], [20, 20, 50, 50, .875, 5],
                [32, 32, 32, 37, .5, 8], [31, 31, 33, 33, .5, 0])
    out, log = run(arm, base)
    np.testing.assert_array_equal(out, base[[1, 0, 2, 3]], strict=True)
    assert log["kept"] == [0, 1, 2, 3]
    assert log["origins"] == [["base", i] for i in (1, 0, 2, 3)]
    assert [r["e_index"] for r in log["events"]] == [1, 2]
    assert all(r["parent"] is None for r in log["events"])
    single, audit = run(arm, rows(), rows([10, 10, 20, 20, .75, 8]))
    assert single.tolist() == [[30, 30, 40, 40, .75, 8]]
    assert audit["origins"] == [["local", 0]]


def test_half_open_center_half_coverage_and_nonoverlapping_neighbor():
    # The first four small boxes have half their area in the 20x20 parent.
    # Only left and top centers are inside. The fifth center is inside but
    # both axes are clipped, so only 6*6/144 is covered. The last just touches.
    d = rows([40, 40, 60, 60, .875, 8], [35, 45, 45, 55, .75, 8],
             [55, 45, 65, 55, .75, 8], [45, 35, 55, 45, .75, 8],
             [45, 55, 55, 65, .75, 8], [34, 34, 46, 46, .625, 8],
             [60, 40, 70, 50, .5, 8])
    for arm in ("N", "G"):
        out, log = run(arm, d)
        assert log["kept"] == [0, 2, 4, 5, 6]
        np.testing.assert_array_equal(out, d[[0, 2, 4, 5, 6]])
        for i in (1, 3):
            assert log["events"][i]["covers"] == [dict(e_index=0, coverage=.5, ratio=.25)]
            assert log["events"][i]["parent"] == 0


def test_parent_itself_is_not_independent_support_at_half_area_and_equal_score():
    base = rows([30, 30, 50, 50, .75, 8])
    local = rows([10, 10, 20, 30, .75, 8])
    before, log = run("E", base, local)
    assert before.tolist() == [[30, 30, 50, 50, .75, 8], [30, 30, 40, 50, .75, 8]]
    assert log["kept"] == [0, 1] and log["origins"] == [["base", 0], ["local", 0]]
    for arm in ("N", "G", "L"):
        out, log = run(arm, base, local)
        np.testing.assert_array_equal(out, base, strict=True)
        e = log["events"][1]
        assert e["parent"] == 0 and e["status"] == "removed"
        assert e["support"] == [] and e["covers"] == [dict(e_index=0, coverage=1., ratio=.5)]


def test_l_protects_base_against_local_and_same_view_even_when_g_removes():
    small = rows([30, 30, 40, 40, .625, 8])
    large = rows([10, 10, 30, 30, .875, 8])
    for base, local in ((small, large), (rows([30, 30, 50, 50, .875, 8], small[0]), rows())):
        out, g = run("G", base, local)
        assert out.tolist() == [[30, 30, 50, 50, .875, 8]] and g["kept"] == [0]
        out, guarded = run("L", base, local)
        assert guarded["kept"] == [0, 1] and guarded["events"][1]["status"] == "scope"
        np.testing.assert_array_equal(out[1:], small)


def test_area_order_multiple_fragments_and_no_removed_parent_cascade():
    # E[0] has the best score but is smaller than E[1]. The narrow box E[3]
    # sits inside E[0], entirely beyond E[1]; its only parent is deleted by N.
    d = rows([35, 20, 55, 40, 1, 8], [10, 10, 50, 50, .875, 8],
             [12, 12, 17, 17, .75, 8], [50, 25, 54, 35, .625, 8])
    out, n = run("N", d)
    assert n["kept"] == [1, 3]
    assert [t["parent"] for t in n["events"]] == [1, None, 1, None]
    assert n["events"][3]["covers"] == []
    np.testing.assert_array_equal(out, d[[1, 3]])
    out, g = run("G", d)
    assert g["events"][0]["status"] == "stronger"
    assert g["events"][3]["parent"] == 0
    np.testing.assert_array_equal(out, d[[0, 1]])


def test_ambiguous_coverage_equal_areas_and_ratio_safeguards():
    d = rows([29, 30, 47, 50, .875, 8], [43, 30, 61, 50, .875, 8],
             [38, 35, 52, 45, .75, 8])
    _, n = run("N", d)
    assert n["kept"] == [0, 1] and n["events"][2]["parent"] == 0
    out, g = run("G", d)
    assert g["events"][2]["status"] == "ambiguous"
    assert [p["e_index"] for p in g["events"][2]["covers"]] == [0, 1]
    np.testing.assert_array_equal(out, d)
    # Equal area never qualifies, even when centers are mutually inside.
    peers = rows([20, 20, 40, 40, .875, 8], [23, 20, 43, 40, .75, 8])
    assert run("N", peers)[1]["kept"] == [0, 1]
    # 210 / 400 is above the G limit, while still sufficiently covered for N.
    unequal = rows([20, 20, 40, 40, .875, 8], [28, 20, 42, 35, .625, 8])
    assert run("N", unequal)[1]["kept"] == [0]
    assert run("G", unequal)[1]["events"][1]["status"] == "large_ratio"


@pytest.mark.parametrize("support,ratio", [
    ([10, 10, 15, 20, .5, 8], .5),
    ([10, 10, 30, 20, .5, 8], 2.),
    ([10, 10, 20, 20, .5, 8], 1.),
])
def test_support_includes_closed_iou_limits_and_pre_fusion_observations(support, ratio):
    # For an exact replica, the local row was already dropped by E. It
    # must remain available for opposite-view corroboration of the base row.
    # The 2x support overlaps the parent by 200/250, so E also removes it.
    d = rows([30, 30, 55, 40, .875, 8], [30, 30, 40, 40, .75, 8])
    out, log = run("G", d, rows(support))
    child = log["events"][1]
    assert child["status"] == "support" and child["parent"] is None
    assert child["support"] == [dict(origin=["local", 0], ratio=ratio,
                                     iou=1. if ratio == 1 else .5)]
    np.testing.assert_array_equal(out[:2], d)


def test_crop_edges_other_classes_and_just_below_half_are_not_support():
    d = rows([15, 20, 50, 50, .875, 8], [20, 30, 30, 40, .75, 8])
    local = rows([0, 10, 10, 20, .875, 8], [1, 10, 10, 20, .75, 0],
                 [1, 10, 5.99, 20, .625, 8])
    _, g = run("G", d, local)
    assert g["events"][1]["parent"] == 0 and g["events"][1]["support"] == []
    assert g["kept"] == [0]


def test_partial_overlap_of_distinct_objects_retains_stronger_small_box():
    # Both predictions in original coordinates exactly match distinct GTs.
    # The small box has center x=339 inside the large box, 60% coverage.
    base = rows([300, 300, 340, 330, .625, 8])
    local = rows([142, 116, 152, 126, .75, 8])
    gt = [dict(class_id=8, box=b) for b in ([300, 300, 340, 330], [334, 308, 344, 318])]
    for arm in ARMS:
        boxes, audit = suppress(arm, 960, 960, base, local)
        hit = match_targets(gt, boxes, [True] * len(boxes))
        if arm == "N":
            assert audit["kept"] == [1] and hit == {0: 0}
        else:
            assert audit["kept"] == [0, 1] and hit == {0: 1, 1: 0}


def test_ambiguity_of_synthetic_nested_independent_obstacles():
    # With two independent GTs, both exactly matched before containment,
    # geometry alone cannot tell the second obstacle from a fragment.
    base = rows([300, 300, 340, 330, .875, 8])
    local = rows([116, 116, 126, 126, .75, 8])
    gt = [dict(class_id=8, box=b) for b in ([300, 300, 340, 330], [308, 308, 318, 318])]
    for arm in ARMS:
        boxes, _ = suppress(arm, 960, 960, base, local)
        assert match_targets(gt, boxes, [True] * len(boxes)) == ({0: 0, 1: 1} if arm == "E" else {0: 0})
    # Translating the independent small object to touch the parent's right
    # edge leaves it in both protected arms and in the unguarded comparison.
    neighbor = rows([148, 116, 158, 126, .75, 8])
    gt[1]["box"] = [340, 308, 350, 318]
    for arm in ARMS:
        boxes, _ = suppress(arm, 960, 960, base, neighbor)
        assert match_targets(gt, boxes, [True, True]) == {0: 0, 1: 1}


def test_invalid_contract_is_not_a_baseline():
    with pytest.raises(ValueError):
        run("X", rows())
    for bad in (rows([2, 2, 61, 10, .75, 8]), rows([1, 1, 2, 2, .5, 9]),
                np.ones((1, 6), dtype=np.float64), rows([0, 0, 1, 1, np.nan, 8])):
        with pytest.raises(ValueError):
            run("L", rows(), bad)
