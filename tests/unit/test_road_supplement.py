"""Hand-computed original/supplement identity and no-refill controls."""

import numpy as np
import pytest

from _road_supplement import inspect_additions, retain


def rows(*data):
    boxes = np.asarray(data, np.float32).reshape(-1, 6)
    boxes.setflags(write=False)
    return boxes


def test_only_new_rows_are_eligible_even_when_new_scores_are_higher():
    pixels = np.full((64, 96, 3), 40, np.uint8)
    pixels[10:20, 10:20] = 200
    pixels[10:20, 40:50] = 200
    pixels[10:20, 70:80] = 10
    pixels.setflags(write=False)
    new = [10, 10, 20, 20, .92, 8]
    old = [40, 10, 50, 20, .85, 8]
    car = [10, 10, 20, 20, .84, 0]
    dark = [70, 10, 80, 20, .84, 8]
    proposed = rows(new, old, car, dark)
    base, extra = inspect_additions(pixels, rows(old, car), proposed)
    assert base == [1, 2] and set(extra) == {0, 3}
    for arm in "PRG":
        result, kept = retain(arm, proposed, extra)
        assert kept == [1, 2, 3]
        np.testing.assert_array_equal(result, rows(old, car, dark), strict=True)
        assert not np.shares_memory(result, proposed)


def test_empty_unknown_and_unobservable_do_not_create_or_evict_rows():
    pixels = np.zeros((10, 10, 3), np.uint8)
    empty = rows()
    proposed = rows([0, 0, 4, 4, .7, 8])
    assert inspect_additions(pixels, empty, empty) == ([], {})
    for d in (empty, proposed):
        _, extra = inspect_additions(pixels, empty, d)
        for arm in "PRG":
            actual, _ = retain(arm, d, extra)
            np.testing.assert_array_equal(actual, d, strict=True)
    with pytest.raises(ValueError):
        retain("?", empty, {})


def test_no_reconstruction_from_approximate_coordinates_or_same_score():
    img = np.zeros((32, 32, 3), np.uint8)
    old = [1, 1, 8, 8, .8, 8]
    other = [12, 12, 18, 18, .8, 8]
    for changes in (rows(), rows(other), rows([1, 1, 8.01, 8, .8, 8]),
                    rows(old, [8, 1, 14, 8, .7, 8]), rows(old, [18, 1, 20, 4, .6, 3]),
                    rows(old, [10, 1, 10, 4, .6, 8]), rows(old, [12, 12, 18, 18, .9, 8])):
        with pytest.raises(ValueError):
            inspect_additions(img, rows(old), changes)
    with pytest.raises(ValueError):
        inspect_additions(img, rows(old, other), rows(other, old))
    with pytest.raises(ValueError):
        inspect_additions(img.astype(np.float32), rows(), rows())


def test_distinguish_polarity_continuity_and_contact_rules():
    image = np.full((8, 28, 3), 100, np.uint8)
    image[2:4, 3:5] = 200     # Only half of the rows have a bright segment.
    image[2:6, 13:15] = 200   # A bright segment and two dark pixels out of eight.
    image[4:6, 12] = 60
    image[2:6, 23:25] = 200   # Bright throughout, no darker contact.
    t = rows([2, 2, 6, 6, .9, 8], [12, 2, 16, 6, .7, 8], [22, 2, 26, 6, .6, 8])
    _, extra = inspect_additions(image, rows(), t)
    for arm, expected in (("P", []), ("R", [0]), ("G", [0, 1])):
        selected, kept = retain(arm, t, extra)
        assert kept == expected
        np.testing.assert_array_equal(selected, t[expected], strict=True)
