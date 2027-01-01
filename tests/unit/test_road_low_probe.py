"""Native-pixel and pre-gate oracles for the six-view obstacle diagnosis."""

import json

import numpy as np
import pytest

from _road_low_probe import probe


GT = [0, 0, 20, 20]


def arrays(n=13608):
    return np.zeros((13, n), np.float32), np.zeros((n, 4), np.float64)


def test_competition_ties_geometry_and_off_target_neighbor():
    raw, native = arrays()
    native[:7] = [
        [0, 0, 10, 20], [0, 0, 15, 20], GT, [0, 0, 12, 20],
        [0, 0, 9, 20], [19, 0, 24, 10], [20, 0, 21, 10],
    ]
    raw[12, :7] = [.5, .5, .875, .75, .625, .99, 1.]
    raw[9, 0] = .375
    raw[4, 2:4] = .875
    # The S16 origin is inside. Its prediction is too wide for a
    # local comparison even though it intersects the target.
    native[10368] = [0, 0, 41, 10]
    raw[12, 10368] = .9375
    for a in (raw, native):
        a.setflags(write=False)
    r = probe(raw, native, "base", GT, .5)
    # Areas 200, 300, 400 and 240 all qualify. The third row ties
    # class 0 and the fourth loses. The first two tie for the peak.
    assert (r["geometry"], r["top"], r["passed"]) == (4, 2, 2)
    assert (r["best_iou"], r["best"]["anchor"], r["best"]["winner"]) == (1., 2, 0)
    assert (r["competing"]["anchor"], r["competing"]["margin"]) == (2, 0.)
    assert (r["anchor"], r["peak"], r["iou"], r["shortfall"]) == (0, .5, .5, 0.)
    assert (r["rival"], r["rival_score"], r["margin"]) == (5, .375, .125)
    assert (r["neighbor"]["anchor"], r["neighbor"]["peak"]) == (4, .625)
    assert r["neighbor"]["iou"] == pytest.approx(.45)
    assert r["inside"] and r["centers"] == 2
    assert r["centers_by_stride"] == {"8": 1, "16": 1, "32": 0}
    assert json.loads(json.dumps(r, allow_nan=False)) == r


def test_absent_geometry_competing_only_and_weak_before_cut():
    raw, native = arrays()
    raw[12, 0] = .875
    native[0] = [20, 0, 21, 10]  # Touches the GT despite the grid center inside it.
    r = probe(raw, native, "base", GT, .5)
    assert r["geometry"] == 0 and r["best_iou"] == 0
    assert r["peak"] is r["anchor"] is r["center"] is r["neighbor"] is r["competing"] is None
    native[0] = GT
    raw[11, 0] = .9375
    r = probe(raw, native, "base", GT, .5)
    assert r["geometry"] == 1 and r["top"] == r["passed"] == 0
    assert r["anchor"] is r["stride"] is r["shortfall"] is None
    assert r["competing"]["winner"] == 7 and r["competing"]["margin"] == -.0625
    raw[11, 0] = 0
    raw[12, 0] = np.nextafter(np.float32(.5), np.float32(0))
    weak = probe(raw, native, "base", GT, .5)
    assert weak["top"] == 1 and weak["passed"] == 0 and weak["anchor"] == 0
    assert weak["shortfall"] == 2.**-25 and weak["competing"] is None
    raw[12, 0] = .5
    assert probe(raw, native, "base", GT, .5 + 2.**-26)["passed"] == 1


@pytest.mark.parametrize("view,n,anchor,level,stride,y,x,center", [
    ("base", 13608, 10367, 0, 8, 71, 143, [2048 - 64/9, 1024 - 64/9]),
    ("mirror_full", 13608, 10368, 1, 16, 0, 0, [2048 - 128/9, 128/9]),
    ("local", 13608, 0, 0, 8, 0, 0, [410 + 307/72, 205 + 307/72]),
    ("mirror_local", 13608, 12959, 1, 16, 35, 71, [410 + 307/36, 819 - 307/36]),
    ("local", 13608, 12960, 2, 32, 0, 0, [410 + 307/18, 205 + 307/18]),
    ("mirror_local", 13608, 13607, 2, 32, 17, 35, [410 + 307/18, 819 - 307/18]),
    ("flipped", 9450, 7199, 0, 8, 59, 119, [128/15, 1024 - 128/15]),
    ("small", 9450, 7200, 1, 16, 0, 0, [256/15, 256/15]),
    ("small", 9450, 8999, 1, 16, 29, 59, [2048 - 256/15, 1024 - 256/15]),
    ("flipped", 9450, 9000, 2, 32, 0, 0, [2048 - 512/15, 512/15]),
    ("small", 9450, 9449, 2, 32, 14, 29, [2048 - 512/15, 1024 - 512/15]),
])
def test_grid_identity_even_when_regression_moves_away(view, n, anchor, level, stride, y, x, center):
    raw, native = arrays(n)
    # The box lies at the local crop edge. These are raw, pre-crop-filter candidates.
    native[anchor] = target = [410, 205, 412, 207]
    raw[12, anchor] = .25
    r = probe(raw, native.astype(np.float32), view, target, .5)
    assert (r["anchor"], r["level"], r["stride"], r["y"], r["x"]) == (anchor, level, stride, y, x)
    assert r["box"] == target and not r["inside"]
    np.testing.assert_allclose(r["center"], center, atol=1e-10, rtol=0)


def test_half_open_grid_center_and_clipped_native_boxes():
    raw, native = arrays()
    native[580] = [64, 64, 65, 65]  # S8, row 4 col 4. Center at (64,64).
    raw[12, 580] = .75
    a = probe(raw, native, "base", [64, 64, 65, 65], .5)
    b = probe(raw, native, "base", [63, 63, 64, 64], .5)
    assert a["centers"] == 1 and a["inside"] and a["shortfall"] == -.25
    assert b["centers"] == 0 and b["geometry"] == 0


def test_wrong_shape_range_and_view_are_not_missing_detections():
    raw, native = arrays()
    for bad in (raw[:-1], raw[:, :-1], raw.astype(np.float64)):
        with pytest.raises(ValueError):
            probe(bad, native, "base", GT, .5)
    for bad in (np.nan, np.inf, -.1, 1.01):
        copy = raw.copy()
        copy[12, 0] = bad
        with pytest.raises(ValueError):
            probe(copy, native, "base", GT, .5)
    for bad in ([2, 2, 1, 3], [0, 0, np.inf, 4], [0, 0, 2049, 1], [1, -1, 2, 3]):
        copy = native.copy()
        copy[0] = bad
        with pytest.raises(ValueError):
            probe(raw, copy, "base", GT, .5)
        with pytest.raises(ValueError):
            probe(raw, native, "base", bad, .5)
    for view, cut in (("small", .5), ("other", .5), ("base", 0), ("base", np.nan), ("base", True)):
        with pytest.raises(ValueError):
            probe(raw, native, view, GT, cut)
    with pytest.raises(ValueError):
        probe(raw, native[:-1], "local", GT, .5)
