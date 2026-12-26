"""Closed-form derivatives for a tiny linear head on a stride-16 grid."""

import json
import math

import numpy as np
import pytest
import torch
from _night_assignment_direction import directions

FIRST = 16 * 72  # center y=264. The preceding row has y=248 (padding).
NEAR = FIRST + 73
FAR = FIRST + 71  # same row, opposite edge


def example():
    # A logit at each named point is a linear form of the two stem parameters.
    # Shared zero coefficients give an independently observable zero-norm probe.
    probes = {k: torch.zeros(n, requires_grad=True) for k, n in
              (("stem", 2), ("backbone_end", 1), ("head16", 1), ("bias16", 9))}
    features = torch.zeros(72 * 72, 2)
    features[FIRST + 10] = torch.tensor([1, 0])
    features[FIRST + 11] = torch.tensor([0, 1])
    features[FIRST] = torch.tensor([1, -1])
    features[NEAR] = torch.tensor([3, 4])
    features[FAR] = torch.tensor([0, 1])
    shared = features @ probes["stem"] + 0 * probes["backbone_end"] + probes["head16"]
    cls = shared.reshape(1, 72, 72) + probes["bias16"][:, None, None]
    raw = torch.cat([torch.zeros(64, 72, 72), cls]).unsqueeze(0).expand(2, -1, -1, -1)
    scaled = torch.full_like(raw, 32.0)
    chosen = scaled[1, 67].flatten()
    chosen.zero_()
    chosen[[FIRST + 10, FIRST + 11, FIRST, NEAR, FAR]] = torch.tensor([-2., -1., 4., 1., 2.]) * 32
    # Other-class foreground, upper padding and lower padding cannot enter the VJP.
    chosen[[FIRST + 1, FIRST - 72, 56 * 72]] = 512
    positive = np.zeros(72 * 72, dtype=bool)
    positive[[FIRST, FIRST + 10, FIRST + 11, FIRST + 72]] = True
    fg = positive.copy()
    fg[FIRST + 1] = True
    return dict(raw16=raw, scaled16=scaled, slot=1, category=3, fg=fg,
                owned_positive=positive, probes=probes, scale=32)


def test_isolated_vjps_and_unweighted_logit_response():
    data = example()
    result = directions(**data)
    json.dumps(result, allow_nan=False)
    groups = result["groups"]
    assert result["zero_indices"] == [FIRST + 72]
    assert groups["near_down"]["indices"] == [NEAR]
    assert groups["other"]["count"] == 40 * 72 - 5 - 1
    assert 55 * 72 in groups["other"]["indices"]
    assert groups["up"]["mass"] == 3
    assert groups["down"]["mass"] == 4
    assert groups["near_down"]["mass"] == 1
    assert groups["other"]["mass"] == 2
    # Stem gradients: up=(-2,-1), down=(4,-4), near=(3,4), other=(0,2).
    assert groups["up"]["norms"]["stem"] == pytest.approx(math.sqrt(5))
    assert groups["near_down"]["norms"]["stem"] == 5
    assert groups["other"]["norms"]["bias16"] == 2
    pairs = result["pairs"]
    assert pairs["near_down__up"]["stem"] == pytest.approx(dict(
        cosine=-10 / (5 * math.sqrt(5)), projection=-2, negative_dot=-3.5, per_mass=-3.5
    ))
    assert pairs["near_down__down"]["stem"] == pytest.approx(dict(
        cosine=-4 / (5 * math.sqrt(32)), projection=-0.125, negative_dot=1, per_mass=1
    ))
    assert pairs["other__up"]["stem"]["per_mass"] == -0.5
    assert pairs["other__down"]["stem"]["negative_dot"] == 2
    assert pairs["near_down__up"]["bias16"]["cosine"] == -1
    assert pairs["near_down__down"]["bias16"]["cosine"] == 1
    assert pairs["near_down__up"]["head16"]["negative_dot"] == -1
    zero = pairs["other__up"]["backbone_end"]
    assert zero == dict(cosine=None, projection=None, negative_dot=0, per_mass=0)
    # A second reader of the same graph must not see accumulated gradients.
    rider = data["scaled16"][1, 70]
    rider.zero_()
    rider[16, 0], rider[17, 1] = 32, 64
    again = directions(**(data | {"category": 6}))
    assert again["groups"]["near_down"]["norms"]["stem"] == 10
    assert again["groups"]["down"]["norms"]["bias16"] == 1
    assert again["groups"]["up"]["count"] == 0
    assert again["pairs"]["near_down__down"]["stem"]["negative_dot"] == 2
    assert all(p.grad is None for p in data["probes"].values())
    bias, = torch.autograd.grad(data["raw16"][1, 67, 17, 1], data["probes"]["bias16"])
    assert bias.tolist() == [0, 0, 0, 1, 0, 0, 0, 0, 0]


def test_no_downward_positive_and_no_background_mass():
    data = example()
    data["scaled16"][1, 67].zero_()
    data["scaled16"][1, 67, 16, 10] = -32
    result = directions(**data)
    assert result["groups"]["down"]["count"] == 0
    assert result["groups"]["near_down"]["indices"] == []
    assert result["groups"]["other"]["count"] == 40 * 72 - 5
    assert all(v is None for v in result["pairs"]["near_down__up"]["stem"].values())
    pair = result["pairs"]["other__up"]["stem"]
    assert pair == dict(cosine=None, projection=0, negative_dot=0, per_mass=None)


@pytest.mark.parametrize("case", ["shape", "fg", "ownership", "sign", "nan", "slot", "class",
                                  "scale", "dirty", "alias"])
def test_reject_misaligned_or_contaminated_sources(case):
    data = example()
    if case == "shape":
        data["scaled16"] = data["scaled16"][:, :, :71]
    elif case == "fg":
        data["fg"] = data["fg"].astype(int)
    elif case == "ownership":
        data["fg"][FIRST] = False
    elif case == "sign":
        data["scaled16"][1, 67, 17, 1] = -1
    elif case == "nan":
        data["scaled16"][1, 67, 16, 10] = torch.nan
    elif case == "slot":
        data["slot"] = 2
    elif case == "class":
        data["category"] = 8
    elif case == "scale":
        data["scale"] = 0
    elif case == "dirty":
        data["probes"]["stem"].grad = torch.ones(2)
    elif case == "alias":
        data["probes"]["head16"] = data["probes"]["backbone_end"]
    with pytest.raises(ValueError):
        directions(**data)
