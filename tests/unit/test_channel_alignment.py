"""Controlled numerical and isolation checks using a real PyTorch BN forward."""

import math

import pytest
import torch
from torch import nn

from _channel_alignment import MASKS, aligned


# Independent assignments from the frozen protocol, including the one-step shift.
ARMS = {
    "baseline": (),
    "six": (21, 53, 5, 59, 27, 18),
    "motor": (21, 53, 5),
    "rider": (59, 27, 18),
    "control": (22, 54, 6, 60, 28, 19),
    "all": tuple(range(64)),
}


def _model(bn):
    model = nn.Module()
    head = nn.Module()
    unit = nn.Module()
    unit.bn = bn
    head.cv3 = nn.Sequential(nn.Identity(), nn.Sequential(nn.Identity(), nn.Sequential(nn.Identity(), unit)))
    model.model = nn.ModuleList([nn.Identity() for _ in range(23)] + [head])
    return model.requires_grad_(False).eval()


@pytest.fixture
def data():
    bn = nn.BatchNorm2d(64, eps=1.0)
    model = _model(bn)
    bn.weight.fill_(2)
    bn.bias.fill_(4)
    bn.running_mean.fill_(-2)
    bn.running_var.fill_(3)
    bn.weight[53], bn.bias[53] = -3, 1
    bn.running_mean[53], bn.running_var[53] = 0, 8
    x = torch.full((1, 64, 72, 72), 1e18)
    x[:, :, 56:] = -1e18
    shifts = torch.arange(64)[:, None, None]
    # Equal counts overall, unequal per row and column. A spatial-axis-only
    # reduction cannot reproduce the full content statistics.
    x[:, :, 16:46, :36] = shifts - 1
    x[:, :, 46:56, :36] = shifts + 7
    x[:, :, 16:26, 36:] = shifts - 1
    x[:, :, 26:56, 36:] = shifts + 7
    x[:, 53, 16:56] = 10
    return model, bn, x


@torch.no_grad()
def test_all_arms_hand_calculated_contents_exact_exclusions_and_order(data):
    model, bn, x = data
    assert list(MASKS.items()) == list(ARMS.items())
    original = bn(x)
    source = x.clone()
    state = {name: t.clone() for name, t in model.state_dict().items()}
    for arm, chosen in ARMS.items():
        with aligned(model, arm):
            if not chosen:
                assert not bn._forward_hooks
            result = bn(x)
        assert not bn._forward_hooks
        assert torch.equal(result[:, :, :16], original[:, :, :16])
        assert torch.equal(result[:, :, 56:], original[:, :, 56:])
        other = sorted(set(range(64)) - set(chosen))
        if other:
            assert torch.equal(result[:, other], original[:, other])
        for j in chosen:
            # Equal counts of j-1 and j+7 give population variance 16.
            # Source std=2 and mixed mean=-1.5+0.1j. Channel 53 is constant,
            # has mixed mean 1, std 2.8 and a negative affine coefficient.
            expected = torch.empty((40, 72))
            if j == 53:
                expected.fill_(1 - 27 / 2.8)
            else:
                divisor = 1.8 + math.sqrt(17) / 10
                low = 4 + (1 + 1.8 * j) / divisor
                high = 4 + (17 + 1.8 * j) / divisor
                expected[:10] = low
                expected[10:30, :36] = low
                expected[10:30, 36:] = high
                expected[30:] = high
            # Allow FP32 reduction and affine rounding, below the difference
            # caused by a sample (N-1) variance on these 2,880 elements.
            torch.testing.assert_close(result[0, j, 16:56], expected, rtol=1e-6, atol=2e-6)
            assert not torch.equal(result[0, j, 16:56], original[0, j, 16:56])
        assert torch.equal(bn(x), original) and torch.equal(x, source)
        assert all(torch.equal(model.state_dict()[k], t) for k, t in state.items())


@torch.no_grad()
def test_later_observer_frame_independence_and_exception_cleanup(data):
    model, bn, x = data
    original = bn(x)
    seen = []

    def observe(layer, args, output):
        seen.append(output.clone())

    with pytest.raises(RuntimeError, match="interrupted"):
        with aligned(model, "six"):
            with pytest.raises(ValueError, match="hook"), aligned(model, "all"):
                pytest.fail("Two active interventions would invalidate the comparison")
            with bn.register_forward_hook(observe):
                first = bn(x)
                assert not torch.equal(first, original)
                assert torch.equal(seen[0], first)
                bn(torch.zeros_like(x))
                assert torch.equal(bn(x), first)
                assert len(seen) == 3
            raise RuntimeError("interrupted")
    assert not bn._forward_hooks and torch.equal(bn(x), original)


@pytest.mark.parametrize("shape", [(2, 64, 72, 72), (1, 64, 71, 72), (1, 64, 72, 73)])
@torch.no_grad()
def test_reject_other_map_sizes_and_remove_intervention(data, shape):
    model, bn, x = data
    original = bn(x)
    with pytest.raises(ValueError, match="stride-16"), aligned(model, "motor"):
        bn(torch.zeros(shape))
    assert not bn._forward_hooks and torch.equal(bn(x), original)


def test_reject_gradients_changed_mode_precision_and_nonfinite_input(data):
    model, bn, x = data
    with torch.enable_grad(), pytest.raises(ValueError, match="gradients"), aligned(model, "six"):
        bn(x)
    with torch.no_grad(), aligned(model, "control"):
        model.training = True  # leave BN frozen to avoid an update in its own forward
        with pytest.raises(ValueError, match="evaluation"):
            bn(x)
        model.training = False
        x[0, 22, 55, 71] = float("nan")
        with pytest.raises(ValueError, match="Nonfinite"):
            bn(x)
        bn.double()
        with pytest.raises(ValueError, match="FP32"):
            bn(torch.zeros_like(x, dtype=torch.float64))
    assert not bn._forward_hooks


def test_invalid_arm_or_unfrozen_state_refused_before_forward(data):
    model, bn, _ = data
    with pytest.raises(ValueError, match="arm"), aligned(model, "adaptive"):
        pytest.fail("An unknown mask must not silently fall back to baseline")
    model.train()
    with pytest.raises(ValueError, match="frozen"), aligned(model, "motor"):
        pytest.fail("Training would update running buffers")
    model.eval()
    bn.train()
    with pytest.raises(ValueError, match="frozen"), aligned(model, "rider"):
        pytest.fail("The target normalization must itself be frozen")
    bn.eval()
    bn.running_var[0] = -1
    with pytest.raises(ValueError, match="state"), aligned(model, "all"):
        pytest.fail("Negative source variance")
    assert not bn._forward_hooks


@pytest.mark.parametrize("bn", [
    nn.BatchNorm2d(32), nn.BatchNorm2d(64, affine=False),
    nn.BatchNorm2d(64, track_running_stats=False), nn.Identity(),
])
def test_refuse_fused_or_incompatible_head(bn):
    with pytest.raises(ValueError, match="frozen"), aligned(_model(bn), "six"):
        pytest.fail("The exact BN contract is required")
    assert not bn._forward_hooks
