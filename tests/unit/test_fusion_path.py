"""Analytic neck graph: two independent lateral inputs and a competing return path."""

import json
import math
from types import SimpleNamespace

import pytest
import torch
from _fusion_path import trace_fusion
from torch.nn import functional as F


def example(*, bypass=False):
    # s=1, lateral l and fine map h yield b13=2s+2l, b17=b13-avg(h).
    # b19=3*b17-b13=4s+4l-3*avg(h). Its head has a bias and mixed signs.
    t = {
        "b09": torch.ones((1, 1, 1, 1), requires_grad=True),
        "b06": torch.tensor([[[[2., 4.], [6., 8.]]]], requires_grad=True),
        "b04": torch.full((1, 1, 4, 4), 3., requires_grad=True),
    }
    t["b10"] = 2 * t["b09"]
    t["b11"] = F.interpolate(t["b10"], scale_factor=2, mode="nearest")
    t["b12"] = torch.cat([t["b11"], t["b06"]], dim=1)
    t["b13"] = t["b12"][:, :1] + 2 * t["b12"][:, 1:]
    t["b14"] = F.interpolate(t["b13"], scale_factor=2, mode="nearest")
    t["b15"] = torch.cat([t["b14"], t["b04"]], dim=1)
    t["b16"] = t["b15"][:, :1] - t["b15"][:, 1:]
    t["b17"] = F.avg_pool2d(t["b16"], 2)
    t["b18"] = torch.cat([t["b17"], t["b13"]], dim=1)
    t["b19"] = 3 * t["b18"][:, :1] - t["b18"][:, 1:]
    if bypass:
        # Same visible features, but an illegal third route to b13.
        t["b19"] = t["b19"] + (t["b13"] - t["b13"].detach())
    t["p16_dw1"] = t["b19"] + 1
    u = t["p16_dw1"]
    t["p16_pw1"] = torch.cat([-2 * u, u, 0 * u], dim=1)
    t["p16_dw2"] = t["p16_pw1"] * .5
    t["p16_pw2"] = t["p16_dw2"] + 1
    weight = torch.zeros(9, 3, 1, 1)
    weight[3, :, 0, 0] = torch.tensor([2., -3., 0.])
    weight[6, :, 0, 0] = torch.tensor([1., 0., 5.])
    return dict(branch=[SimpleNamespace(weight=weight)], taps=t, y=0, x=0,
                channels=(0, 1, 2), category=3)


def test_direct_return_separate_and_signed_sensitivity_is_not_activation():
    data = example()
    results = trace_fusion(**data)
    json.dumps(results, allow_nan=False)
    first, second, no_signal = results
    assert [r["value"] for r in results] == [-6, -9, 0]
    assert [r["weight"] for r in results] == [2, -3, 0]
    # d0/db19=-2. At b13 the direct derivative is +2 and via b14 it is -6.
    assert first["splits"]["b13"]["direct"] == dict(grad_norm=2, dot=12, positive=12, negative=0)
    assert first["splits"]["b13"]["return_path"] == dict(
        grad_norm=6, dot=-36, positive=0, negative=-36
    )
    assert first["layers"]["b13"] == dict(grad_norm=4, dot=-24, positive=0, negative=-24)
    assert first["layers"]["b18"] == pytest.approx(
        dict(grad_norm=math.sqrt(40), dot=-6, positive=12, negative=-18)
    )
    assert first["splits"]["b18"]["b13"]["dot"] == 12
    assert first["splits"]["b18"]["b17"]["dot"] == -18
    assert first["splits"]["b15"]["b14"]["grad_norm"] == 3
    assert first["splits"]["b15"]["b04"]["dot"] == 18
    assert first["splits"]["b12"]["b11"]["dot"] == -8
    assert first["splits"]["b12"]["b06"]["dot"] == -16
    assert first["layers"]["b09"]["dot"] == -8
    # Channel 1 has an extra shift: contribution -9, derivative times b19=-4.5.
    assert second["layers"]["b19"]["dot"] == -4.5
    assert all(layer["grad_norm"] == 0 for layer in no_signal["layers"].values())
    assert trace_fusion(**data) == results
    assert all(data["taps"][name].grad is None for name in ("b09", "b06", "b04"))


def test_other_class_other_corner_and_constant_readout():
    data = example()
    # Lower-right b19 = 4 + 4*8 - 9 = 27, h_0=-27 and h_2=1.
    rows = trace_fusion(**(data | dict(y=1, x=1, channels=(2, 0, 1), category=6)))
    assert [r["channel"] for r in rows] == [2, 0, 1]
    assert [r["value"] for r in rows] == [5, -27, 0]
    assert rows[0]["layers"]["p16_pw2"]["dot"] == 5
    assert rows[0]["layers"]["b19"]["grad_norm"] == 0
    assert rows[1]["layers"]["b06"]["dot"] == -32
    assert rows[1]["layers"]["b09"]["dot"] == -4
    assert rows[1]["layers"]["b04"]["dot"] == 9


def test_invisible_bypass_fails_the_backward_identity():
    with pytest.raises(ValueError, match="gradient route"):
        trace_fusion(**example(bypass=True))


@pytest.mark.parametrize("case", ["swapped", "dirty", "detached", "nonleaf", "nan"])
def test_reject_changed_route_or_dirty_probe(case):
    data = example()
    t = data["taps"]
    if case == "swapped":
        t["b15"] = t["b15"].flip(1)
    elif case == "dirty":
        t["b04"].grad = torch.ones_like(t["b04"])
    elif case == "detached":
        t["b14"] = t["b14"].detach()
    elif case == "nonleaf":
        t["b09"] = t["b09"] + 0
    else:
        data["branch"][0].weight[3, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        trace_fusion(**data)


@pytest.mark.parametrize("bad", [
    dict(y=-1), dict(x=2), dict(x=True), dict(category=8), dict(channels=(0, 2, 0)),
    dict(channels=(1, 2, 3)), dict(channels=(1, 2, False)),
])
def test_reject_wrong_target_coordinates_and_duplicate_channels(bad):
    with pytest.raises(ValueError):
        trace_fusion(**(example() | bad))
