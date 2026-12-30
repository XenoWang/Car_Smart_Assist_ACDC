"""Hand-counted native RGB, pixel-center and control-selection examples."""

import numpy as np
import pytest

from _road_texture import negative, texture


def test_unmixed_ring_and_interior_differences():
    rgb = np.full((4, 4, 3), 100, np.uint8)
    rgb[1:3, 1:3] = np.array([[40, 30], [20, 10]])[..., None]
    mask = np.ones((4, 4), np.uint8)
    mask[1:3, 1:3] = 2
    mask[0] = [2, 255, 255, 255]
    out = texture(rgb, mask, [1, 1, 3, 3])
    # The inner four lumas have population variance 125. Four internal
    # adjacencies differ by 10, 10, 20, 20. No border jump contributes.
    assert out == pytest.approx(dict(
        pixels=4, mean=25, std=125**.5, gradient=15, contrast=75,
        ring_pixels=12, ring_road=8/12, ring_obstacle=1/12, ring_unknown=3/12,
    ), rel=0, abs=1e-12)  # binary64 arithmetic on byte-valued inputs


def test_half_open_centers_clipped_ring_and_rgb_order():
    rgb = np.zeros((3, 3, 3), np.uint8)
    rgb[0] = [[100, 0, 0], [0, 0, 200], [0, 100, 0]]
    mask = np.ones((3, 3), np.uint8)
    out = texture(rgb, mask, [.5, .5, 2.5, 1.5])
    # Only red and blue are inside. Green at the right endpoint is
    # one of four surround pixels after clipping at the top and left.
    assert (out["pixels"], out["ring_pixels"]) == (2, 4)
    assert [out[k] for k in ("mean", "gradient", "contrast")] == pytest.approx(
        [26.35, 7.1, 11.675], abs=1e-12, rel=0)


def test_unobservable_is_not_flat():
    out = texture(np.zeros((1, 1, 3), np.uint8), np.ones((1, 1), np.uint8), [0, 0, 1, 1])
    assert out["ring_pixels"] == 0 and out["std"] == 0
    assert all(out[k] is None for k in ("gradient", "contrast", "ring_road", "ring_obstacle", "ring_unknown"))


def test_control_excludes_geometry_and_contamination_without_rounding():
    mask = np.ones((5, 10), np.uint8)
    mask[2, 2], mask[1, 5], mask[1, 9] = 255, 2, 2
    seed = [3.5, 1.5, 5.5, 3.5]
    # -2 and +2 contain unknown/obstacle. -3 violates the view. +3 has
    # positive geometric overlap despite the exclusion containing no center.
    # +4 ends at 9.5 so the last obstacle is outside the half-open rectangle.
    excluded = [[6.55, 1.6, 6.65, 2.1]]
    assert negative(mask, seed, [], [1, 1, 10, 4]) == [6.5, 1.5, 8.5, 3.5]
    assert negative(mask, seed, excluded, [1, 1, 10, 4]) == [7.5, 1.5, 9.5, 3.5]


def test_control_prefers_same_row_then_nearest_and_keeps_touching_edges():
    mask = np.ones((6, 7), np.uint8)
    seed = [2, 2, 4, 4]
    assert negative(mask, seed, [], [0, 0, 7, 6]) == [0, 2, 2, 4]
    mask[0, 3] = 255
    assert negative(mask, seed, [], [2, 0, 4, 6]) == [2, 4, 4, 6]
    assert negative(mask, seed, [[2, 4, 4, 6]], [2, 0, 4, 6]) is None
    assert negative(np.full_like(mask, 255), seed, [], [0, 0, 7, 6]) is None


def test_reject_invalid_geometry_and_incompatible_pixels():
    mask = np.ones((4, 4), np.uint8)
    for box in ([0, 0, np.nan, 1], [1, 2, 1, 4], [0, 0, .3, .3], [-1, 0, 1, 2]):
        with pytest.raises(ValueError):
            negative(mask, box, [], [0, 0, 4, 4])
    with pytest.raises(ValueError):
        negative(mask, [0, 0, 2, 2], [], [1, 0, 4, 4])
    with pytest.raises(ValueError):
        texture(np.zeros((3, 4, 3), np.uint8), mask, [0, 0, 1, 1])
    with pytest.raises(ValueError):
        negative(mask.astype(float), [1, 1, 2, 2], [], [0, 0, 4, 4])
