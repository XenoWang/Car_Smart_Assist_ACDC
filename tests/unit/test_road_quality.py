"""Hand-computed native coordinates for the 100x100 image, crop [20,80)^2."""

import json

import numpy as np
import pytest

from _road_quality import ARMS, rank


def rows(*items):
    result = np.asarray(items, np.float32).reshape(-1, 6)
    result.setflags(write=False)
    return result


def check(arm, base, local, expected, *quality):
    out, audit = rank(arm, 100, 100, base, local, *quality)
    np.testing.assert_array_equal(out, expected, strict=True)
    assert not np.shares_memory(out, base) and not np.shares_memory(out, local)
    json.dumps(audit, allow_nan=False)
    return audit


@pytest.mark.parametrize("arm,first,second", [
    ("E", "base", "base"), ("S", "local", "base"),
    ("R", "local", "local"), ("D", "base", "local"),
])
def test_rank_preserves_slots_and_original_confidences(arm, first, second):
    # Two 10x10 pairs, each displaced by one pixel (IoU = 90/110).
    # A high-scoring singleton shifts the E slots away from both input indices.
    assert ARMS == tuple("ESRD")
    base = rows([50, 50, 60, 60, .8, 8], [5, 6, 7, 8, .7, 2], [30, 30, 40, 40, .6, 8])
    local = rows([45, 45, 52, 52, .99, 8], [11, 10, 21, 20, .95, 8], [30, 31, 40, 41, .66, 8])
    # D must not multiply spreads by pitch again (32*8 < 22*14).
    qb = [dict(pitch=14, spread=21), dict(pitch=8, spread=1), dict(pitch=14, spread=22)]
    ql = [dict(pitch=8, spread=1), dict(pitch=8, spread=32), dict(pitch=8, spread=20)]
    a = [31, 30, 41, 40, .6, 8] if first == "local" else [30, 30, 40, 40, .6, 8]
    b = [50, 51, 60, 61, .8, 8] if second == "local" else [50, 50, 60, 60, .8, 8]
    expected = rows([65, 65, 72, 72, .99, 8], b, [5, 6, 7, 8, .7, 2], a)
    audit = check(arm, base, local, expected, *((qb, ql) if arm in "RD" else ()))
    assert audit["origins"] == [["local", 0], ["base", 0], ["base", 1], ["base", 2]]
    if arm != "E":
        assert audit["pairs"] == [
            dict(slot=1, base=0, local=2, chosen=second, iou=9/11),
            dict(slot=3, base=2, local=1, chosen=first, iou=9/11),
        ]


@pytest.mark.parametrize("arm", ["S", "R", "D"])
def test_equal_metrics_keep_base_and_empty_views_stay_empty(arm):
    check(arm, rows(), rows(), rows(), [], [])
    base = rows([30, 30, 40, 40, .75, 8])
    local = rows([11, 10, 21, 20, .75, 8])
    q = [dict(pitch=8, spread=0)] if arm == "D" else [dict(pitch=8)]
    audit = check(arm, base, local, base, q, q)
    assert audit["pairs"] == [dict(slot=0, base=0, local=0, chosen="base", iou=9/11)]


def test_coarser_local_grid_loses_even_with_a_higher_score_and_smaller_spread():
    base = rows([30, 30, 40, 40, .6, 8])
    local = rows([11, 10, 21, 20, .9, 8])
    audit = check("R", base, local, base, [dict(pitch=14, spread=22)], [dict(pitch=17, spread=5)])
    assert audit["pairs"] == [dict(slot=0, base=0, local=0, chosen="base", iou=9/11)]


def test_half_iou_is_retained_and_ineligible_rows_cannot_supply_geometry():
    base = rows([21, 30, 33, 40, .6, 8])
    # The first three proposals touch the crop edge, collapse, or are traffic.
    # The last has 8 pixels of shared width out of 16 and remains independent.
    local = rows([0, 10, 13, 20, .99, 8], [4, 10, 4, 20, .98, 8],
                 [2, 10, 14, 20, .97, 1], [5, 10, 17, 20, .9, 8])
    audit = check("S", base, local, rows([25, 30, 37, 40, .9, 8], base[0]))
    assert audit["pairs"] == []
    assert audit["origins"] == [["local", 3], ["base", 0]]


def test_ambiguity_requires_all_edges_in_both_directions():
    # Shared local proposal [33,45] overlaps both base rows by 9/15.
    # Ignoring its second edge would incorrectly free the second base row.
    base = rows([30, 30, 42, 40, .7, 8], [36, 30, 48, 40, .6, 8])
    shared = [13, 10, 25, 20, .9, 8]
    other = [18, 10, 30, 20, .8, 8]
    for local in (rows(shared), rows(shared, other)):
        assert check("S", base, local, base)["pairs"] == []
    # Two alternatives each covering just the one original row.
    single = rows(base[1])
    assert check("S", single, rows(shared, other), single)["pairs"] == []


def test_protect_other_classes_kept_local_and_simultaneous_alternatives():
    primary = [30, 30, 42, 40, .7, 8]
    alternate = [13, 10, 25, 20, .9, 8]
    traffic = rows(primary, [36, 30, 48, 40, .6, 1])
    assert check("S", traffic, rows(alternate), traffic)["pairs"] == []
    local = rows(alternate, [16, 10, 28, 20, .6, 8])
    assert check("S", rows(primary), local, rows(primary, [36, 30, 48, 40, .6, 8]))["pairs"] == []
    # Stress a mutually conflicting pair even if upstream NMS normally prevents it.
    base = rows(primary, [39, 30, 51, 40, .6, 8])
    assert check("S", base, local, base)["pairs"] == []


@pytest.mark.parametrize("arm,quality", [
    ("X", None), ("R", []), ("R", [dict(pitch=0)]), ("R", [dict(pitch=float("nan"))]),
    ("D", [dict(pitch=8)]), ("D", [dict(pitch=8, spread=-1)]),
])
def test_reject_unaligned_or_invalid_quality_before_ranking(arm, quality):
    with pytest.raises(ValueError):
        rank(arm, 100, 100, rows([30, 30, 40, 40, .7, 8]), rows([11, 10, 21, 20, .9, 8]),
             [dict(pitch=8, spread=1)], quality)
