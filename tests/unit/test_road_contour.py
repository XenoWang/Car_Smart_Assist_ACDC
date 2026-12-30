"""Native pixel and rectangular head examples independent of the real images."""

import json

import numpy as np
import pytest

from _road_contour import contour, partition


FULL = (0, 0, 2048, 1024)
LOCAL = (410, 205, 1638, 819)


def maps():
    return np.full((1024, 2048), -1, np.int32), np.ones((1024, 2048), np.uint8)


def test_instance_rim_ignores_diagonal_and_includes_exterior_and_foreign_neighbor():
    # The center touches a foreign instance only diagonally. The point
    # directly above touches both the image edge and the foreign instance.
    owners = np.array([[1, 0, 0, -1], [0, 0, 0, -1], [0, 0, 0, -1]])
    expected = np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 1, 0]], bool)
    np.testing.assert_array_equal(contour(owners, 0), expected, strict=True)
    owners[1, 2] = 1
    expected[1, 1], expected[1, 2] = True, False
    np.testing.assert_array_equal(contour(owners, 0), expected, strict=True)
    assert contour(np.zeros((1, 4), int), 0).all()


def test_mixed_piece_rest_and_contaminated_neighbors_keep_the_same_reference():
    # First five full-view S8 columns start at pixel indices 0,14,28,43,57.
    owners, sem = maps()
    owners[4, [4, 5, 17, 24, 31]] = 0
    owners[4, [32, 60]] = 1
    owners[35, 35] = 1
    sem[owners >= 0] = 2
    sem[4, 44] = 255
    edge = owners == 0  # Every target pixel is on a one-pixel-thick line.
    for a in (owners, sem, edge):
        a.setflags(write=False)
    fragment = [4.5, 4.5, 24.5, 5.5]  # Pixel indices 4,5,17.
    candidate = [5.5, 4.5, 31.5, 5.5]  # Pixel indices 5,17,24.
    stats, zones = partition(owners, sem, 0, edge, fragment, candidate, FULL, 8, 2, 2)
    assert stats == dict(edge_total=5, edge_covered=3, fg_total=5, fg_covered=3,
                         fragment_edge=3, other_cells=2, center_other=True)
    json.dumps(stats, allow_nan=False)
    assert zones[0].tolist() == ["piece", "mixed", "rest", "other", "other"]
    assert zones[2, 2] == "center" and np.count_nonzero(zones == "road") == 19
    whole, again = partition(owners, sem, 0, edge, fragment, [0, 0, 40, 40], FULL, 8, 2, 2)
    assert whole["edge_covered"] == whole["fg_covered"] == 5
    np.testing.assert_array_equal(again, zones)


def test_large_target_keeps_interior_separate_from_contour():
    owners, sem = maps()
    owners[13:44, 13:44] = 7
    sem[13:44, 13:44] = 2
    box = [14, 14, 28, 28]
    stats, z = partition(owners, sem, 7, contour(owners, 7), box, box, FULL, 8, 2, 2)
    # 31x31 with 29x29 inside. The 14x14 sampled interior contains no edge.
    assert stats["edge_total"] == 120 and stats["fg_total"] == 961
    assert stats["edge_covered"] == stats["fragment_edge"] == 0
    assert stats["fg_covered"] == 196
    assert z[1, 1] == "inner" and z[0, 1] == "rest"


@pytest.mark.parametrize("stride,first,second", [(8, 418, 419), (16, 426, 427), (32, 443, 444)])
def test_crop_origin_and_first_grid_boundary(stride, first, second):
    # Local first cell starts at 410. Its right endpoints are approximately
    # 418.53, 427.06 and 444.11 at the three levels.
    owners, sem = maps()
    owners[205, first:second + 1] = 0
    sem[205, first:second + 1] = 2
    box = [first, 205, second, 206]
    _, z = partition(owners, sem, 0, owners == 0, box, box, LOCAL, stride, 1, 0)
    assert z[1].tolist() == ["outside", "outside", "piece", "rest", "road"]
    assert (z[0] == "outside").all() and z[2, 2] == "center"
    assert np.count_nonzero(z == "outside") == 13


def test_invalid_geometry_and_instance_identity():
    owners, sem = maps()
    owners[1, 1] = 0
    sem[1, 1] = 2
    edge = owners == 0
    box = [1, 1, 2, 2]
    for g in (False, -1, .5):
        with pytest.raises(ValueError):
            contour(owners, g)
    for stride, y, x in ((8, 72, 0), (16, 0, 72), (32, -1, 0), (4, 1, 0)):
        with pytest.raises(ValueError):
            partition(owners, sem, 0, edge, box, box, FULL, stride, y, x)
    with pytest.raises(ValueError):
        partition(owners, sem, 1, edge, box, box, FULL, 8, 0, 0)
    for bad in ([1, 2, 1, 4], [1, np.nan, 2, 3], [-1, 0, 4, 4]):
        with pytest.raises(ValueError):
            partition(owners, sem, 0, edge, box, bad, FULL, 8, 0, 0)
