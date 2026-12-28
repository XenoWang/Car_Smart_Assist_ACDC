"""Hand-derived signed readouts for small, two-channel convolutional paths."""

import json
import math

import pytest
import torch
from torch import nn

from _channel_path import decompose


def _unit(depthwise):
    u = nn.Module()
    if depthwise:
        u.conv = nn.Conv2d(2, 2, 3, padding=1, groups=2, bias=False)
        nn.init.dirac_(u.conv.weight, groups=2)
    else:
        u.conv = nn.Conv2d(2, 2, 1, bias=False)
        nn.init.dirac_(u.conv.weight)
    u.bn = nn.BatchNorm2d(2, eps=0.25)
    u.bn.running_var.fill_(0.75)  # unit source standard deviation including epsilon
    u.act = nn.SiLU()
    return u


def _fixture():
    blocks = [nn.Sequential(_unit(True), _unit(False)) for _ in range(2)]
    branch = nn.Sequential(*blocks, nn.Conv2d(2, 9, 1)).eval()
    with torch.no_grad():
        branch[-1].weight.zero_()
        branch[-1].weight[3, :, 0, 0] = torch.tensor([2., -1.])
        branch[-1].weight[6, :, 0, 0] = torch.tensor([-3., 1.])
        branch[-1].bias.fill_(17)  # classifier bias must never be attributed to a channel
    frame = torch.ones(1, 2, 72, 72)
    frame[:, 0] *= 100
    frame[:, 1] *= 200
    return branch, frame.requires_grad_()


def _measure(branch, frame):
    # Build a real differentiable tape. The oracle below uses only signed
    # path counts, constants and known positions, never a transpose operator.
    taps = {"b19": frame}
    for i in range(2):
        for j, name in enumerate(("dw", "pw")):
            key = f"p16_{name}{i + 1}"
            block = branch[i][j]
            taps[key + "_conv"] = block.conv(frame)
            taps[key + "_bn"] = block.bn(taps[key + "_conv"])
            frame = taps[key] = block.act(taps[key + "_bn"])
    return dict(branch=branch, taps=taps, y=36, x=34, channels=(0, 1), category=3)


@pytest.fixture(scope="module")
def mixed():
    branch, frame = _fixture()
    with torch.no_grad():
        # Channel 0 adds its right neighbor at each depthwise step.
        branch[0][0].conv.weight[0, 0, 1, 2] = 1
        branch[1][0].conv.weight[0, 0, 1, 2] = 1
        branch[0][1].conv.weight[1, 0] = 0.5
        branch[1][1].conv.weight[:, :, 0, 0] = torch.tensor([[1., -0.5], [2., 1.]])
    return _measure(branch, frame)


def test_signed_terms_mixing_orientation_and_preserved_graph(mixed):
    # Interior activations saturate to identity at inputs >=100.
    # (100,200) -> (200,200) -> (200,300) -> (400,300) -> (250,1100).
    first, second = decompose(**mixed)
    assert (first["channel"], second["channel"]) == (0, 1)
    assert first["pw2_inputs"] == [400, -150]
    assert first["pw2_terms"] == [800, -300]
    assert (first["projection"], second["projection"]) == (500, -1100)
    assert first["blocks"]["pw2"]["positive"] == 800
    assert first["blocks"]["pw2"]["negative"] == -300
    # Weight 2 times the first output uses 1.5,3.5,2 copies of input 0
    # and -1 copy of input 1. All noncentral terms lie to the right.
    base = first["b19"]
    assert base["channels"] == [700, -200]
    assert [base[k] for k in ("center", "inner", "outer")] == [-50, 350, 200]
    assert base["spatial"][2] == [0, 0, -50, 350, 200]
    assert second["b19"]["spatial"][2] == [0, 0, -450, -450, -200]
    assert first["residual"] == second["residual"] == 0
    json.dumps([first, second], allow_nan=False)
    # The actual tape remains available to the independent sensitivity pass.
    grad, = torch.autograd.grad(mixed["taps"]["p16_pw2"][0, 0, 36, 34],
                                mixed["taps"]["b19"], retain_graph=True)
    assert grad[0, 0, 36, 34:37].tolist() == pytest.approx([0.75, 1.75, 1.0])
    assert all(p.grad is None for p in mixed["branch"].parameters())
    alternate = decompose(**(mixed | dict(channels=[1, 0], category=6)))
    assert [r["projection"] for r in alternate] == [1100, -750]


@pytest.mark.parametrize("x,expected", [
    (70, [0, 0, -450, -450, 0]),
    (71, [0, 0, -450, 0, 0]),
])
def test_image_edge_is_zero_padded_without_wraparound(mixed, x, expected):
    row, = decompose(**(mixed | dict(channels=[1], y=0, x=x)))
    assert row["b19"]["spatial"][2] == expected
    assert row["b19"]["outer"] == 0
    assert row["projection"] == sum(expected)


@pytest.mark.parametrize("z", [0, -1])
def test_negative_bn_scale_fixed_sigmoid_and_upstream_offsets(z):
    branch, frame = _fixture()
    with torch.no_grad():
        branch[0][0].bn.bias[0] = 50
        branch[1][1].bn.running_mean[0] = 2
        branch[1][1].bn.weight[0] = -2
        branch[1][1].bn.bias[0] = 296 + z
    # BN at the last output maps 150 to z. A derivative would incorrectly
    # use sigmoid(z) + z * sigmoid'(z) at the nonzero example.
    row, = decompose(**(_measure(branch, frame) | dict(channels=(0,))))
    q = 1 / (1 + math.exp(-z))
    assert (row["weight"], row["gain"], row["offset"]) == (2, -2, 300 + z)
    assert row["conv"] == 150 and row["bn"] == z
    assert row["gate"] == pytest.approx(q)
    assert row["projection"] == pytest.approx(2 * z * q)
    assert row["blocks"]["pw2"]["bn"] == 2 * z
    assert row["blocks"]["pw2"]["input"] == pytest.approx(-600 * q)
    assert row["blocks"]["pw2"]["offset"] == pytest.approx((600 + 2 * z) * q)
    assert row["blocks"]["dw1"]["offset"] == pytest.approx(-200 * q)
    assert row["offset_total"] == pytest.approx((400 + 2 * z) * q)
    assert row["b19"]["center"] == pytest.approx(-400 * q)
    assert abs(row["residual"]) < 1e-6


@pytest.mark.parametrize("change", [
    dict(x=-1), dict(y=72), dict(x=True), dict(category=8), dict(channels=[]),
    dict(channels=[0, 0]), dict(channels=[-1]), dict(channels=[2]),
])
def test_invalid_targets_are_rejected(mixed, change):
    with pytest.raises(ValueError):
        decompose(**(mixed | change))


@pytest.mark.parametrize("key", ["p16_pw2_bn", "p16_dw2", "p16_pw1_conv", "b19"])
def test_corrupted_observations_fail_before_attribution(mixed, key):
    values = mixed["taps"][key].detach().clone()
    values[0, 0, 36, 34] += 20
    with pytest.raises(ValueError):
        decompose(**(mixed | dict(taps=mixed["taps"] | {key: values})))
