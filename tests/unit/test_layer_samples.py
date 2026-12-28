import numpy as np
import pytest
from _layer_samples import channel_effect, nearest, photometry


def test_center_first_tie_uses_native_coordinates():
    centers = [[-1, 2], [3, 2], [7, 2], [3, 6]]
    assert nearest([0, 1, 2, 3], centers) == 0
    assert nearest([0.01, 1, 2, 3], centers) == 1
    assert nearest([1, 4, 5, 8], centers) == 3
    for grid in ([], [[3]], [[4, np.inf]]):
        with pytest.raises(ValueError):
            nearest([0, 0, 1, 1], grid)


def test_native_rgb_half_open_fractional_edges_and_population_moments():
    im = np.array([[[255, 0, 0], [0, 0, 255]], [[0, 0, 0], [200, 200, 200]]], np.uint8)
    assert photometry(im, [-0.1, 0, 1, 1])["mean"] == pytest.approx(76.245)
    assert photometry(im, [1, 0, 2, 1])["mean"] == pytest.approx(29.07)
    assert photometry(im, [0.9, 1, 1.1, 2]) == pytest.approx(
        dict(mean=100, std=100, pixels=2, p10=20, p90=180, range80=160))
    assert photometry(im, [1, 1, 2, 2])["std"] == 0
    with pytest.raises(ValueError):
        photometry(im.astype(float), [0, 0, 1, 1])


@pytest.mark.parametrize("bad", [[0, 0, 0, 1], [1, 2, 4, 3], [0, 0, np.nan, 4]])
def test_no_imputed_photometry(bad):
    with pytest.raises(ValueError):
        photometry(np.zeros((2, 2, 3), dtype=np.uint8), bad)


def test_channel_signs_preserve_row_specific_rivals_and_bias():
    features = np.array([[2, -1], [-1, 2]])
    w, b = np.zeros((9, 2)), np.zeros(9)
    w[3], w[5], w[8] = [2, 1], [3, 0], [0, 4]
    b[3], b[8] = -1, 1
    z = np.zeros((2, 9))
    z[:, [3, 5, 8]] = [[2, 6, -3], [-1, -3, 9]]
    t, m, mb, rival = channel_effect(features, w, b, z, 3)
    assert rival.tolist() == [5, 8]
    assert t.tolist() == [[4, -1], [-2, 2]]
    assert m.tolist() == [[-2, -1], [-2, -6]]
    assert mb.tolist() == [-1, -2]
    assert (m.sum(1) + mb).tolist() == [-4, -10]
    with pytest.raises(ValueError, match="mismatch"):
        channel_effect(features[:, ::-1], w, b, z, 3)
    with pytest.raises(ValueError, match="shape"):
        channel_effect(features, w[:8], b, z, 3)
