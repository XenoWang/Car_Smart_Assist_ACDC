"""One-call precision intervention. No training or vendor settings required."""

import math

import pytest
import torch
from torch import nn

from car_smart_assist.perception.assignment_probability import fp32_assignment


class Probe(nn.Module):
    def forward(self, scores, *geometry):
        return scores, geometry


def inputs():
    # The first and last logits are below the FP16 sigmoid rounding threshold.
    row = [-18.4375, -17.0, -10, -1, 0, 1, 2, 10, -20.390625]
    x = torch.tensor([[row, row[::-1]]], dtype=torch.float16, requires_grad=True)
    return x, x.detach().sigmoid(), tuple(torch.tensor([v]) for v in range(5))


def test_sigmoid_uses_original_logits_without_changing_bce_or_geometry():
    x, native, geometry = inputs()
    original = x.detach().clone()
    module = Probe()
    assert native[0, 0, 0].item() == native[0, 0, 8].item() == 0
    assert native[0, 0, 1].item() > 0
    with fp32_assignment(module, x):
        scores, args = module(native, *geometry)
        # A distinct instance is unaffected, even during the intervention.
        assert Probe()(native, *geometry)[0] is native
    assert all(a is b for a, b in zip(args, geometry, strict=True))
    assert scores.dtype == torch.float32 and not scores.requires_grad
    for i, row in enumerate(original[0].tolist()):
        for j, value in enumerate(row):
            reference = 1.0 / (1.0 + math.exp(-value))
            assert math.isclose(scores[0, i, j].item(), reference, rel_tol=2e-6, abs_tol=0)
    assert torch.equal(x, original) and x.requires_grad and x.grad is None
    assert module(native, *geometry)[0] is native
    assert native.dtype == torch.float16 and native[0, 0, 0].item() == 0


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(1, 2, 8, dtype=torch.float16),
        torch.zeros(2, 9, dtype=torch.float16),
        torch.zeros(1, 0, 9, dtype=torch.float16),
        torch.zeros(1, 2, 9, dtype=torch.float32),
        torch.full((1, 2, 9), torch.nan, dtype=torch.float16),
        torch.full((1, 2, 9), torch.inf, dtype=torch.float16),
    ],
)
def test_invalid_logits_cannot_arm_the_adapter(bad):
    module = Probe()
    _, native, geometry = inputs()
    with pytest.raises(ValueError), fp32_assignment(module, bad):
        module(native, *geometry)
    assert module(native, *geometry)[0] is native


@pytest.mark.parametrize("case", ["order", "dtype", "shape", "attached"])
def test_refuse_mismatched_assignment_and_restore(case):
    module = Probe()
    x, native, geometry = inputs()
    wrong = {
        "order": native.flip(1),
        "dtype": native.float(),
        "shape": native[:, :1],
        "attached": x.sigmoid(),
    }[case]
    with pytest.raises(ValueError), fp32_assignment(module, x):
        module(wrong, *geometry)
    assert module(native, *geometry)[0] is native


def test_zero_or_multiple_calls_and_interruption_leave_no_hook():
    x, native, geometry = inputs()
    module = Probe()
    with pytest.raises(RuntimeError, match="Missing"), fp32_assignment(module, x):
        pass
    with pytest.raises(RuntimeError, match="exactly one"), fp32_assignment(module, x):
        module(native, *geometry)
        module(native, *geometry)
    with pytest.raises(RuntimeError, match="six-input"), fp32_assignment(module, x):
        module(native, *geometry[:-1])
    with pytest.raises(LookupError, match="stopped"), fp32_assignment(module, x):
        raise LookupError("stopped")
    assert module(native, *geometry)[0] is native
