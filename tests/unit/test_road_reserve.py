"""Hand-computed view correspondences and protected-slot cases."""

import json

import numpy as np
import pytest

from _road_reserve import ARMS, reserve


def rows(*items):
    boxes = np.array(items, dtype=np.float32).reshape(-1, 6)
    boxes.setflags(write=False)
    return boxes


def check(arm, base, small, flipped, mirror, expected, sources):
    out, audit = reserve(arm, 100, 100, base, small, flipped, mirror)
    np.testing.assert_array_equal(out, expected, strict=True)
    assert audit["origins"] == sources
    assert not any(np.shares_memory(out, view) for view in (base, small, flipped, mirror))
    json.dumps(audit, allow_nan=False)
    return audit


@pytest.mark.parametrize("arm,indices", [
    ("E", []), ("N", [0, 1, 2]), ("M", [3, 4]), ("U", [3, 5, 4]),
    ("F", [0, 1]), ("X", [0, 2]), ("T", [0]),
])
def test_sources_overlap_and_stable_order(arm, indices):
    assert ARMS == tuple("ENMUFXT")
    # Each large row has width 12. Offset 4 gives 8/16 = .5 and
    # offset 5 gives 7/17 < .5. Rows 1 and 2 have just one witness each.
    a = [2, 5, 14, 15, .75, 8]
    b = [2, 25, 14, 35, .625, 8]
    c = [2, 45, 14, 55, .5, 8]
    ma = [6, 5, 18, 15, .95, 8]
    mc = [6, 45, 18, 55, .8, 8]
    fb = [6, 25, 18, 35, .9, 8]
    small = rows(a, b, c)
    flipped = rows(fb, [6, 5, 18, 15, .7, 8], [7, 45, 19, 55, .7, 8])
    mirror = rows(ma, mc, [6, 25, 18, 35, .9, 2], [6, 5, 6, 15, .9, 8])
    values = [a, b, c, ma, mc, fb]
    origins = [["small", 0], ["small", 1], ["small", 2],
               ["mirror", 0], ["mirror", 1], ["flipped", 0]]
    check(arm, rows(), small, flipped, mirror, rows(*(values[i] for i in indices)),
          [origins[i] for i in indices])


@pytest.mark.parametrize("arm", ARMS)
def test_no_candidates(arm):
    check(arm, rows(), rows(), rows(), rows(), rows(), [])


def test_contact_can_steal_a_hit_but_one_positive_gap_is_safe():
    # A single GT [10,10,30,20] has area 200. Either abutting half
    # has IoU .5 with it, so a higher-scoring right half could win.
    old = [10, 10, 20, 20, .6, 8]
    touching = [20, 10, 30, 20, .99, 8]
    corner = [20, 20, 30, 30, .98, 8]
    separated = [20.125, 10, 30, 20, .95, 8]
    traffic = [20, 10, 30, 20, .75, 1]
    rejected = [21, 19, 30, 25, .9, 8]
    vertical = [10, 20.125, 19, 30, .75, 8]
    audit = check("N", rows(traffic, old), rows(touching, corner, separated, rejected, vertical),
                  rows(), rows(), rows(separated, traffic, vertical, old),
                  [["small", 2], ["base", 0], ["small", 4], ["base", 1]])
    assert audit["rejected"] == [["small", 0, "base_contact"], ["small", 1, "base_contact"],
                                 ["small", 3, "new_contact"]]


def test_bidirectional_ambiguity_is_checked_before_base_contact():
    # A and B each overlap their common witness by 9/15. Only A
    # touches the existing obstacle. Discarding A first would admit B.
    a = [20, 10, 32, 20, .8, 8]
    b = [26, 10, 38, 20, .7, 8]
    peer = [23, 10, 35, 20, .9, 8]
    base = rows([14, 10, 21, 20, .6, 8])
    audit = check("X", base, rows(a, b), rows(), rows(peer), base, [["base", 0]])
    assert audit["support"] == [dict(small=0, mirror=None), dict(small=1, mirror=None)]
    # Reversing the roles must not select the nearest or highest-scoring witness.
    check("F", rows(), rows(peer), rows(a, b), rows(), rows(), [])
    check("T", rows(), rows(peer), rows(peer), rows(a, b), rows(), [])


def test_preserve_full_base_and_use_only_residual_capacity():
    base = rows(*([i, 1, i + 1, 2, .5, 0] for i in range(100)))
    low = [10, 30, 20, 32, .6, 8]
    best = [30, 30, 40, 32, .9, 8]
    mirror = rows([60, 30, 70, 32, .9, 8])
    original = [["base", i] for i in range(100)]
    audit = check("U", base, rows(low), rows(best), mirror, base, original)
    assert len(audit["rejected"]) == 3 and all(r[-1] == "capacity" for r in audit["rejected"])
    check("U", base[:-1], rows(low), rows(best), mirror, rows(best, *base[:-1]),
          [["flipped", 0], *original[:-1]])


def test_reject_malformed_views_and_unordered_base():
    empty = rows()
    for bad in (np.empty((0, 5), np.float32), empty.astype(np.float64), rows([1, 1, 3, 4, .8, 9]),
                rows([1, 1, 101, 4, .8, 8]), rows([8, 1, 7, 5, .7, 8]), rows([1, 1, 2, 3, np.nan, 8])):
        with pytest.raises(ValueError):
            reserve("T", 100, 100, empty, empty, empty, bad)
    with pytest.raises(ValueError, match="confidence"):
        reserve("N", 100, 100, rows([1, 1, 2, 2, .5, 8], [8, 8, 9, 9, .7, 8]), empty, empty, empty)
    with pytest.raises(ValueError):
        reserve("?", 100, 100, empty, empty, empty, empty)
    with pytest.raises(ValueError):
        reserve("E", 0, 100, empty, empty, empty, empty)
