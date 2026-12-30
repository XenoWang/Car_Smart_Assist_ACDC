"""Analytic spatial kernels for independent, non-additive obstacle readouts."""

import json

import numpy as np
import pytest
import torch
from torch import nn

from _road_intervention import intervene


def layout():
    zones = np.full((5, 5), "other", dtype="U8")
    zones[2, 2] = "center"
    zones[0, 1], zones[1, 3], zones[2, 4] = "piece", "rest", "mixed"
    zones[3, 2], zones[4, 0] = "inner", "road"
    return zones


def test_signed_groups_with_saturation_and_original_state():
    conv = nn.Conv2d(2, 9, 5, padding=2)
    branch = nn.Sequential(conv, nn.ReLU()).eval()
    with torch.no_grad():
        conv.weight.zero_()
        conv.bias.fill_(100)
        conv.bias[8] = -17
        conv.weight[8, :, 2, 2] = torch.tensor([4., 3.])
        conv.weight[8, 0, 0, 1], conv.weight[8, 1, 1, 3] = 6, 3
        conv.weight[8, 0, 2, 4], conv.weight[8, 1, 3, 2] = -3, 1
        conv.weight[8, 0, 4, 0], conv.weight[8, 1, 1, 1] = 5, -1
    source = torch.ones(1, 2, 8, 11)
    source[:, 1] = 2
    source.requires_grad_()
    before = source.detach().clone()
    saved = {name: t.clone() for name, t in branch.state_dict().items()}
    # ReLU(10 + 6 + 6 - 3 + 2 + 5 - 2 - 17) = 7. Dropping all
    # contour support saturates at zero, unlike summing individual drops.
    result = intervene(branch, source, 3, 7, 7, layout())
    assert result["baseline"] == 7
    assert result["counts"] == dict(center=1, piece=1, rest=1, mixed=1, inner=1,
                                    road=1, other=19, edge=3, external=20, neighbors=24)
    assert result["drops"] == dict(center=7, piece=6, rest=6, mixed=-3, inner=2,
                                   road=5, other=-2, edge=7, external=3, neighbors=7)
    json.dumps(result, allow_nan=False)
    assert torch.equal(source, before) and source.requires_grad and source.grad is None
    assert all(torch.equal(t, saved[k]) for k, t in branch.state_dict().items())
    assert all(not m.training for m in branch.modules())


def test_top_right_corner_empty_groups_and_axis_orientation():
    branch = nn.Conv2d(1, 9, 5, padding=2, bias=False).eval()
    with torch.no_grad():
        branch.weight.zero_()
        branch.weight[8, 0] = torch.arange(1, 26).reshape(5, 5)
    zones = np.full((5, 5), "outside", dtype="U8")
    zones[2, :3] = ["piece", "road", "center"]
    zones[3, :3] = ["road", "rest", "road"]
    # At the last column of a two-row image the surviving kernel entries
    # are [11, 12, 13] and [16, 17, 18]. All other entries hit padding.
    result = intervene(branch, torch.ones(1, 1, 2, 7), 0, 6, 87, zones)
    assert result["counts"] == dict(center=1, piece=1, rest=1, mixed=0, inner=0,
                                    road=3, other=0, edge=2, external=3, neighbors=5)
    assert result["drops"] == dict(center=13, piece=11, rest=17, mixed=0, inner=0,
                                   road=46, other=0, edge=28, external=46, neighbors=74)


def test_reject_drift_training_and_misaligned_maps():
    branch = nn.Sequential(nn.Conv2d(1, 9, 1, bias=False)).eval()
    with torch.no_grad():
        branch[0].weight.fill_(1)
    src = torch.ones(1, 1, 5, 5)
    with pytest.raises(ValueError, match="drifted"):
        intervene(branch, src, 2, 2, 0, layout())
    for bad in (src[0], src.repeat(2, 1, 1, 1), src.double()):
        with pytest.raises(ValueError, match="FP32"):
            intervene(branch, bad, 2, 2, 1, layout())
    for y, x in ((-1, 1), (2, 5), (True, 1), (1, 2.2)):
        with pytest.raises(ValueError, match="anchor"):
            intervene(branch, src, y, x, 1, layout())
    with pytest.raises(ValueError, match="output"):
        intervene(nn.Identity().eval(), src, 2, 2, 1, layout())
    branch[0].train()
    with pytest.raises(ValueError, match="frozen"):
        intervene(branch, src, 2, 2, 1, layout())


def test_reject_malformed_or_inconsistent_partition():
    src = torch.ones(1, 1, 5, 5)
    branch = nn.Conv2d(1, 9, 1, bias=False).eval()
    with torch.no_grad():
        branch.weight.fill_(1)
    for y, x, label in ((2, 2, "mixed"), (1, 3, "center"), (0, 4, "outside"), (2, 3, "unknown")):
        zones = layout()
        zones[y, x] = label
        with pytest.raises(ValueError, match="center|boundary|zone"):
            intervene(branch, src, 2, 2, 1, zones)
    with pytest.raises(ValueError, match="boundary"):
        intervene(branch, src, 0, 2, 1, layout())
    with pytest.raises(ValueError, match="partition"):
        intervene(branch, src, 2, 2, 1, layout()[:4])
