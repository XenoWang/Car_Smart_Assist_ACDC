"""Small independent oracles for frozen point and branch observations."""

import math

import numpy as np
import pytest
import torch
from torch import nn

from _road_head import ablate, context, edges, impulses, position, readout


@pytest.mark.parametrize("index, expected", [
    (0, (0, 8, 0, 0)), (10367, (0, 8, 71, 143)), (10368, (1, 16, 0, 0)),
    (12959, (1, 16, 35, 71)), (12960, (2, 32, 0, 0)), (13607, (2, 32, 17, 35)),
])
def test_rectangular_row_order(index, expected):
    assert position(index) == expected


@pytest.mark.parametrize("index", [-1, True, 13608, 2.5])
def test_bad_head_index(index):
    with pytest.raises(ValueError):
        position(index)


def test_signed_channel_mass_separates_bias_and_runner_up():
    w = np.zeros((9, 2))
    w[8] = [2, -1]
    w[6] = [0, 1]
    bias = np.zeros(9)
    bias[6], bias[8] = -1, -3
    scores = np.zeros(9)
    scores[6], scores[8] = 3, -1
    row = readout([3, 4], w, bias, scores)
    assert row["norm"] == 5 and row["cosine"] == pytest.approx(2 / (5 * math.sqrt(5)))
    assert row["contribution"] == [6, -4] and row["margin_terms"] == [6, -8]
    assert row["positive"] == 6 and row["negative"] == -4
    assert row["rival"] == 6 and row["margin"] == -4 and row["bias"] == -3
    assert readout([0, 0], w, bias, bias)["cosine"] is None
    wrong = scores.copy()
    wrong[0] = .25
    with pytest.raises(ValueError):
        readout([3, 4], w, bias, wrong)


def test_individual_impulses_reconstruct_mixed_signs_with_a_separate_bias():
    layer = nn.Conv2d(2, 9, 1).eval()
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.fill_(-8)
        layer.weight[8, :, 0, 0] = torch.tensor([2., -1.])
        x = torch.zeros(1, 2, 3, 4)
        x[0, :, 1, 2] = torch.tensor([3., 4.])
        z = torch.full((9,), -8.)
        z[8] = -6
        pieces, checks = impulses(layer, x, 1, 2, z)
        assert pieces[8].tolist() == [6., -4.] and not pieces[:8].any()
        assert checks["impulse_max"] == 0 and not checks["strict_exceeded"]
        w = layer.weight[:, :, 0, 0].numpy()
        row = readout([3., 4.], w, layer.bias.numpy(), z.numpy(), measured=pieces)
        assert row["nominal"] == row["contribution"] == [6., -4.]
        pieces[8] += [1., -1.]  # Wrong per-channel values with a correct total.
        with pytest.raises(ValueError, match="operand"):
            readout([3., 4.], w, layer.bias.numpy(), z.numpy(), measured=pieces)
        with pytest.raises(AssertionError):
            impulses(layer, x, 1, 2, z + 1)
        with pytest.raises(ValueError):
            impulses(nn.Conv2d(2, 9, 3).eval(), x, 1, 2, z)


def test_uniform_and_two_point_edge_distributions_are_shift_invariant():
    z = np.zeros((4, 16))
    z[1] = -1000
    z[1, [0, 2]] = [0, math.log(3)]
    z[3] = -1000
    z[3, 15] = 0
    d = edges(z)
    np.testing.assert_allclose(d["mean"], [7.5, 1.5, 7.5, 15])
    np.testing.assert_allclose(d["variance"], [21.25, .75, 21.25, 0])
    np.testing.assert_allclose(d["top4"], [.25, 1, .25, 1])
    np.testing.assert_allclose(d["peak_gap"], [0, .5, 0, 1])
    assert d["entropy"][0] == pytest.approx(1) and d["entropy"][3] == 0
    np.testing.assert_allclose(edges(z + 80)["entropy"], d["entropy"])
    z[2, 8] = np.nan
    with pytest.raises(ValueError):
        edges(z)


def test_sparse_road_cells_keep_unknown_pixels_and_clip_at_frame():
    mask = np.full((1024, 2048), 255, dtype=np.uint8)
    mask[:8, :8] = 1
    mask[2:4, 2:4] = 2
    info = context(mask, np.array([3., 3.]), 2.)
    assert info["pixel"] == 2
    assert info["center"] == dict(pixels=4, road=0, obstacle=4, unknown=0)
    assert info["inner"] == dict(pixels=32, road=32, obstacle=0, unknown=0)
    assert info["outer"] == dict(pixels=28, road=28, obstacle=0, unknown=0)
    assert context(mask, np.array([7., 7.]), 2.)["inner"]["unknown"] == 20
    with pytest.raises(ValueError):
        context(mask, np.array([-1., 0.]), 2.)


def test_two_convolution_path_counts_and_baseline_guard():
    # The 5x5 kernel has coefficients [1,2,3,2,1] in each dimension.
    # Center has mass 9, central square 49 and the whole kernel 81.
    branch = nn.Sequential(nn.Conv2d(1, 1, 3, padding=1, bias=False),
                           nn.Conv2d(1, 9, 3, padding=1, bias=True)).eval()
    with torch.no_grad():
        for unit in branch:
            unit.weight.fill_(1)
        branch[1].bias.fill_(-100)
    x = torch.ones(1, 1, 9, 11)
    assert ablate(branch, x, 3, 6, -19) == dict(center=9, inner=40, outer=32, neighbors=72)
    assert torch.all(x == 1)
    with pytest.raises(ValueError, match="drifted"):
        ablate(branch, x, 3, 6, 81)
    with pytest.raises(ValueError, match="frozen"):
        ablate(branch, x.repeat(2, 1, 1, 1), 3, 6, -19)
