"""Independent hand-computed cases for the frozen road localization comparisons."""

import json

import numpy as np
import pytest

from _road_joint import ARMS, joint


def rows(*items):
    return np.asarray(items, dtype=np.float32).reshape(-1, 6)


SEED = (40, 40, 50, 50, .75, 8)
ORIGIN = [["local", 7]]


def probe(arm, full, local=()):
    out, audit = joint(arm, rows(SEED), ORIGIN, rows(*full), rows(*local))
    json.dumps(audit, allow_nan=False)
    event, = audit["changes"]
    assert event["before"] == list(SEED[:4]) and event["e_index"] == 0
    assert audit["kept"] == ([0] if len(out) else [])
    assert audit["origins"] == (ORIGIN if len(out) else [])
    if len(out):
        assert event["after"] == out[0, :4].tolist()
        assert out[0, 4:].tolist() == [.75, 8]
    return out, event


@pytest.mark.parametrize("arm", tuple("EWHJK"))
def test_pools_alone_never_create_outputs_or_change_base_boxes(arm):
    assert ARMS == tuple("EWHJK")
    pool = rows([40, 30, 50, 50, .99, 3])
    out, log = joint(arm, rows(), [], pool, pool)
    np.testing.assert_array_equal(out, rows(), strict=True)
    assert log == {"origins": [], "kept": [], "changes": []}
    base = rows(SEED, [40, 40, 50, 50, .7, 5], [1, 1, 1, 9, .6, 0])
    origins = [["base", i] for i in range(3)]
    out, log = joint(arm, base, origins, pool, pool)
    np.testing.assert_array_equal(out, base, strict=True)
    assert not np.shares_memory(out, base)
    assert log == {"origins": origins, "kept": [0, 1, 2], "changes": []}


def test_weighted_edges_use_inclusive_iou_and_original_anchor_tie_break():
    # Two boxes contain the whole 100-pixel seed and have area 200.
    # Anchor 8 wins the score tie. Its upper edge has one quarter of the weight.
    donors = [[40, 35, 50, 55, .25, 12], [40, 30, 50, 50, .25, 8],
              [40, 29, 50, 50, .875, 1], [40, 40, 50, 50, .125, 2]]
    for pool in (donors, donors[::-1]):
        out, event = probe("W", pool)
        np.testing.assert_array_equal(out, rows([40, 37.5, 50, 50, .75, 8]), strict=True)
        assert event["full"] == dict(anchor=8, box=[40, 30, 50, 50], score=.25)
        assert event["status"] == "fused" and event["local"] is None
        assert not event["fallback"]


def test_hull_uses_seed_coverage_size_and_bottom_boundaries():
    # The final donor covers 50/100, is 4x in both dimensions and ends 5px below.
    # Each higher-scoring alternative violates exactly one of those conditions.
    full = [[5, 15, 44, 55, .9, 0], [4, 15, 45, 55, .9, 1],
            [5, 14, 45, 55, .9, 2], [5, 16, 45, 56, .9, 3],
            [40, 40, 50, 50, .125, 5], [5, 15, 45, 55, .25, 4]]
    out, event = probe("H", full)
    np.testing.assert_array_equal(out, rows([5, 15, 50, 55, .75, 8]), strict=True)
    assert event["full"]["anchor"] == 4
    assert event["local"] is None and event["status"] == "fused"


@pytest.mark.parametrize("arm", ["J", "K"])
def test_corroboration_uses_product_and_rejects_narrow_or_small_donors(arm):
    # Each of the first two donors has twice the seed area. Its outer half
    # has IoU exactly .5 and does not touch the inside of the other donor.
    full = [[40, 30, 50, 50, .875, 17], [30, 40, 50, 50, .5, 22],
            [40, 26, 49, 50, 1, 3], [31, 40, 50, 50, 1, 4], [25, 41, 50, 50, 1, 5]]
    local = [[40, 30, 50, 40, .25, 7], [30, 40, 40, 50, .75, 9],
             [30, 40, 40, 50, .75, 1], [40, 30, 50, 39, 1, 0]]
    # 0.5 * 0.75 beats 0.875 * 0.25; the final local row has only 90/200 IoU.
    out, event = probe(arm, full, local)
    np.testing.assert_array_equal(out, rows([30, 40, 50, 50, .75, 8]), strict=True)
    assert event["full"]["anchor"] == 22 and event["local"]["anchor"] == 1
    assert event["w_support"] is None and event["status"] == "fused"


def test_pair_tie_is_lexicographic_and_product_is_not_rounded_to_fp32():
    # The exact equal-products case orders by full anchor before local anchor.
    full = [[40, 30, 50, 50, .5, 18], [30, 40, 50, 50, .5, 2]]
    local = [[40, 30, 50, 40, .5, 3], [30, 40, 40, 50, .5, 4]]
    out, event = probe("J", full, local)
    assert out[0, :4].tolist() == [30, 40, 50, 50] and event["local"]["anchor"] == 4
    # (1/2 - 2^-24)(1/2 + 2^-24) is less than 1/4 but rounds to 1/4 in FP32.
    full[1][4] -= 2**-24
    local[1][4] += 2**-24
    out, event = probe("J", full, local)
    assert out[0, :4].tolist() == [40, 30, 50, 50] and event["full"]["anchor"] == 18


@pytest.mark.parametrize("box", [
    [40, 26, 49, 50],  # 9 x 24, area qualifies but too narrow
    [25, 41, 50, 50],  # 25 x 9, area qualifies but too short
    [31, 40, 50, 50],  # 19 x 10, both dimensions qualify but area is only 190
])
def test_exact_local_confirmation_cannot_bypass_size_checks(box):
    donor = [[*box, .875, 1]]
    out, event = probe("J", donor, donor)
    assert event["status"] == "fallback" and event["local"] is None
    np.testing.assert_array_equal(out, rows(SEED))


def test_k_distinguishes_confirmation_from_geometric_fallback_or_deletion():
    # The large pair has no W support (IoU 1/3), yet K must still accept J.
    donor = [[40, 20, 50, 50, .125, 6]]
    out, event = probe("K", donor, donor)
    assert out[0, :4].tolist() == [40, 20, 50, 50] and not event["fallback"]
    for arm in ("W", "J"):
        out, event = probe(arm, donor)
        np.testing.assert_array_equal(out, rows(SEED))
        assert event["status"] == "fallback" and event["full"] is None
    for arm in ("E", "H", "W", "J", "K"):
        # A collapsed high-score row must not be used as support.
        out, event = probe(arm, [[40, 40, 40, 40, 1, 7]])
        assert event["fallback"] == (arm != "E")
        if arm == "K":
            assert not len(out) and event["status"] == "rejected"
        else:
            np.testing.assert_array_equal(out, rows(SEED))
    out, event = probe("K", [[40, 30, 50, 50, .25, 2]])
    np.testing.assert_array_equal(out, rows(SEED))
    assert event["w_support"]["anchor"] == 2
    assert event["status"] == "fallback" and event["full"] is None


def test_base_is_protected_even_at_lower_score_and_traffic_never_suppresses():
    inputs = rows(SEED, [40, 30, 50, 50, .6, 5], [40, 30, 50, 50, .5, 8])
    origins = [["local", 7], ["base", 4], ["base", 8]]
    donors = rows([40, 30, 50, 50, .25, 6])
    inputs.setflags(write=False)
    donors.setflags(write=False)
    control, e = joint("E", inputs, origins, donors, donors)
    np.testing.assert_array_equal(control, inputs, strict=True)
    assert e["changes"][0]["status"] == "original"
    out, log = joint("H", inputs, origins, donors, rows())
    np.testing.assert_array_equal(out, inputs[1:], strict=True)
    assert log["kept"] == [1, 2] and log["origins"] == origins[1:]
    change, = log["changes"]
    assert change["status"] == "duplicate" and change["suppressed_by"] == 2
    assert change["suppression_iou"] == 1 and change["after"] == [40, 30, 50, 50]
    boundary = rows(SEED, inputs[1], [40, 10, 50, 50, .5, 8])
    out, log = joint("H", boundary, origins, donors, rows())
    assert log["kept"] == [0, 1, 2]  # same-class 200/400 overlap stays
    np.testing.assert_array_equal(out[1:], boundary[1:])


def test_cross_local_suppression_prefers_score_then_stable_e_order():
    sources = [["local", 6], ["local", 1]]
    donor = rows([30, 40, 50, 50, .125, 12])
    for score, winner in ((.75, 0), (.875, 1)):
        seeds = rows(SEED, [30, 40, 40, 50, score, 8])
        out, log = joint("H", seeds, sources, donor, rows())
        assert log["kept"] == [winner] and log["origins"] == [sources[winner]]
        assert log["changes"][1 - winner]["suppressed_by"] == winner
        np.testing.assert_array_equal(out, rows([30, 40, 50, 50, score, 8]))


@pytest.mark.parametrize("change", [
    dict(arm="Z"), dict(boxes=rows(SEED).astype(float)), dict(boxes=np.zeros((101, 6), np.float32)),
    dict(boxes=rows([1, 1, 2, 2, .9, 2])), dict(origins=[]), dict(origins=[["large", 1]]),
    dict(origins=[["local", True]]), dict(origins=ORIGIN * 2, boxes=rows(SEED, SEED)),
    dict(full=rows([1, 1, 2, 2, np.nan, 2])), dict(full=rows([1, 1, 2, 2, .5, 3.5])),
    dict(full=rows([1, 1, 2, 2, .4, 2], [2, 2, 3, 3, .5, 2])),
    dict(local=rows([2, 1, 1, 2, .75, 1])), dict(local=rows([1, 1, 2, 2, 1.1, 3])),
    dict(local=np.zeros((1, 5), np.float32)),
])
def test_invalid_contract_is_not_a_fallback(change):
    args = dict(arm="J", boxes=rows(SEED), origins=ORIGIN, full=rows(), local=rows())
    with pytest.raises(ValueError):
        joint(**(args | change))
