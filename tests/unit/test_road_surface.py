"""Hand-computed pixel and connectivity oracles for the mirror-only diagnostics."""

import json

import numpy as np
import pytest

from _road_surface import inspect_patch


BOX = [2, 2, 6, 6]


def test_bright_stripe_and_dark_foot_at_exact_quarter():
    rgb = np.full((8, 8, 3), 100, np.uint8)
    rgb[2:6, 3:5] = 200
    # Eight white pixels each contribute 200 - 100 - 1.
    plain = inspect_patch(rgb, BOX)
    assert plain == dict(observable=True, pixels=16, rows=4, cols=4, positive=792.,
                         negative=0., run=4, dark_pixels=0, foot_pixels=8, dark=False,
                         bright=True, ridge=True, guarded=True)
    rgb[4:6, 2] = 60
    # Two darker cells, each 100 - 60 - 1, in the last eight pixels.
    dark = inspect_patch(rgb, BOX)
    assert dark == dict(plain, negative=78., dark_pixels=2, dark=True, guarded=False)
    assert json.loads(json.dumps(dark, allow_nan=False)) == dark
    rgb[4, 2] = 99
    fewer = inspect_patch(rgb, BOX)
    assert fewer == dict(plain, negative=39., dark_pixels=1)
    # A shadow continuing below is not a dark contact relative to the road below.
    rgb[4, 2] = 60
    rgb[6:, 2:6] = 61
    assert inspect_patch(rgb, BOX) == dict(plain, negative=78.)


def test_rgb_units_fractional_endpoints_and_read_only_input():
    rgb = np.zeros((4, 7, 3), np.uint8)
    rgb[:3, 2:5] = [[100, 0, 0], [0, 100, 0], [0, 0, 100]]
    rgb.setflags(write=False)
    # Exactly columns 2,3,4 and rows 0,1,2. Excesses 28.9,57.7,10.4 per row.
    d = inspect_patch(rgb, [2.5, .5, 5.5, 3.5])
    assert d["positive"] == pytest.approx(291., abs=1e-12, rel=0)
    assert (d["pixels"], d["run"], d["guarded"]) == (9, 3, True)
    # Red only: unequal red/blue weights expose a channel swap.
    red = np.zeros_like(rgb)
    red[:3, 2:5, 0] = 100
    assert inspect_patch(red, [2, 0, 5, 3])["positive"] == pytest.approx(260.1, abs=1e-12, rel=0)


def test_rowwise_two_sided_noise_and_asymmetric_shadow():
    rgb = np.zeros((4, 11, 3), np.uint8)
    # Left median 30, MAD 10; right median 56, MAD 5.
    # Only the excess over 76 and the deficit below 10 count.
    rgb[:3] = np.array([20, 30, 40, 76, 77, 100, 10, 9, 51, 56, 61])[:, None]
    d = inspect_patch(rgb, [3, 0, 8, 3])
    assert (d["positive"], d["negative"], d["run"]) == (75, 3, 3)
    assert d["bright"] and d["ridge"]
    # A step from shade to sunlight sits between the two sides on each row.
    rgb[:3, :3] = 20
    rgb[:3, 3:8] = 100
    rgb[:3, 8:] = 180
    rgb[1] = 200
    s = inspect_patch(rgb, [3, 0, 8, 3])
    assert (s["positive"], s["negative"], s["run"]) == (0, 0, 0)
    assert not s["bright"] and not s["ridge"] and not s["guarded"]


def test_dark_object_even_medians_and_tied_residuals():
    rgb = np.full((8, 8, 3), 100, np.uint8)
    rgb[2:6, 3] = 0
    d = inspect_patch(rgb, BOX)
    assert d["negative"] == 396 and d["dark"] and not d["bright"]
    rgb[2:6, 4] = 200
    tie = inspect_patch(rgb, BOX)
    assert tie["positive"] == tie["negative"] == 396 and tie["run"] == 4
    assert not tie["bright"] and not tie["ridge"]
    # The two-pixel wings average 80 and 100; both MADs are 10.
    rgb[2:6] = np.array([70, 90, 59, 60, 120, 121, 90, 110])[:, None]
    d = inspect_patch(rgb, BOX)
    assert (d["positive"], d["negative"]) == (4, 4)


def test_disconnected_stripes_touching_edges_and_branching_paths():
    rgb = np.full((9, 12, 3), 100, np.uint8)
    box = [3, 0, 9, 6]  # Width 6 needs at least two consecutive pixels.
    rgb[:6, 3] = 255
    assert inspect_patch(rgb, box)["run"] == 0
    rgb[:3, 3:5] = 255
    rgb[3:6, 5:7] = 255
    half = inspect_patch(rgb, box)
    assert half["bright"] and half["run"] == 3 and not half["ridge"]
    # Separate left and right chains, then merge. The right one is longer.
    rgb.fill(100)
    rgb[:4, 7:9] = 255
    rgb[2:4, 3:5] = 255
    rgb[4, 3:9] = 255
    rgb[5, 3:5] = 255
    both = inspect_patch(rgb, box)
    assert both["run"] == 6 and both["ridge"] and both["guarded"]
    rgb[3] = 100
    assert inspect_patch(rgb, box)["run"] == 3


@pytest.mark.parametrize("box,pixels", [
    ([1, 1, 4, 4], 9), ([4, 1, 7, 4], 9), ([2, 4, 6, 8], 16),
    ([2, 3, 6, 7], 16), ([2, 1, 4, 5], 8), ([2, 1, 5, 3], 6),
    ([2, 1, 2.25, 5], 0),
])
def test_missing_context_or_subpixel_keeps_box(box, pixels):
    d = inspect_patch(np.zeros((8, 8, 3), np.uint8), box)
    assert d["pixels"] == pixels and not d["observable"]
    assert all(d[k] is None for k in ("positive", "negative", "run", "foot_pixels", "dark_pixels"))
    assert all(d[k] is False for k in ("bright", "ridge", "dark", "guarded"))


def test_reject_invalid_rectangle_image_or_coordinate_types():
    rgb = np.zeros((8, 8, 3), np.uint8)
    for bad in ([0, 0, 3], [0, 0, np.inf, 4], [-1, 0, 2, 2], [0, 1, 9, 3],
                [2, 1, 2, 5], [1, 2, 5, 1], [True, 0, 5, 4], ["1", 0, 4, 6]):
        with pytest.raises(ValueError):
            inspect_patch(rgb, bad)
    for bad in (None, rgb[:, :, 0], rgb[:, :, :2], rgb.astype(np.float32)):
        with pytest.raises(ValueError):
            inspect_patch(bad, BOX)
