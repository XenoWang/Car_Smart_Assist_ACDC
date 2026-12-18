"""Hand-derived controls for the scale replay. No trainer or parameter updates."""
import math

import pytest
import torch

from _obstacle_scale import gradient_budget, obstacle_reference, signal_counts, window_stage
from _obstacle_windows import GradientWindow


def test_carry_through_three_epoch_boundaries_and_one_transition():
    # The target increments every 103 batches, starting halfway through the first interval.
    # Last completed indices before the four cuts are 513, 1024, 1530 and 2058.
    p = torch.tensor([0.0], requires_grad=True)
    w = GradientWindow([p], amp=False, schedule="warmup", capture_unscaled=True)
    records, tails = [], []
    first = None
    for i in range(2060):
        result = w.add(i, (torch.tensor([1.0]),), True)
        if result is not None:
            records.append(result)
            if result["start"] == 1531:
                first = w.unscaled
                assert result["end"] == 1546 and result["norm"] == 16.0
                assert result["post_norm"] == pytest.approx(10.0, rel=1e-6)
        else:
            assert w.unscaled is None
        if (i + 1) % 515 == 0:
            tails.append((len(records), w.tail()["pending"]))
    assert tails == [(192, 1), (254, 5), (292, 14), (325, 1)]
    assert first.item() == 16.0 and p.grad is None and p.item() == 0.0
    assert window_stage(1531, 1546) == "crossing"
    assert window_stage(1545, 1560) == "steady"
    assert window_stage(1529, 1544) == "warmup"
    assert records[-1]["start"] == 2043 and records[-1]["end"] == 2058
    with pytest.raises(ValueError):
        window_stage(1, 0)


def test_interaction_can_cancel_or_amplify_and_residual_cannot_disappear():
    original = torch.tensor([6., 8.])
    kept = torch.tensor([3., 4.])
    added = torch.tensor([-3., 0.])
    out = gradient_budget(original, kept, added, torch.tensor([0., 4.]))
    assert out["status"] == "ok" and out["delta_sq"] == -84
    assert out["original_change_sq"] == -75 and out["direct_sq"] == 9
    assert out["interaction"] == -18 and out["residual_sq"] == 0
    same = gradient_budget(original, kept, kept, original)
    assert same["interaction"] == 50 and same["delta_sq"] == 0
    # Same final norm with the wrong direction. A scalar-only closure check would miss this.
    wrong = gradient_budget(original, kept, kept, -original)
    assert wrong["status"] == "unresolved" and wrong["relative_closure"] == 2
    assert gradient_budget(original, kept, -kept, kept * 0)["status"] == "zero"
    assert gradient_budget(original, kept, added * math.inf, kept)["status"] == "nonfinite"
    with pytest.raises(ValueError, match="Unaligned"):
        gradient_budget(original, kept, added[:1], kept)


def test_positive_outside_roi_and_true_zeros_are_distinguished():
    # Two original rows, divisor four: coefficient 1. Zero logit gives probability 1/2.
    target = torch.tensor([1., 0., 0., .5, .25])
    roi = torch.tensor([False, True, False, True, True])
    ref = obstacle_reference(torch.zeros(5, dtype=torch.float16), target, roi, 2, 4.)
    assert ref.tolist() == [-.5, .5, 0., 0., .25]
    observed = torch.tensor([-.5, 0., 0., 0., 0.])
    summary = signal_counts(ref, observed, target > 0)
    assert summary["positive"] == dict(nonzero=2, lost=1, reference_l1=.75, lost_l1=.25, absolute_error=.25)
    assert summary["background"]["nonzero"] == summary["background"]["lost"] == 1
    assert summary["background"]["lost_l1"] == .5
    assert obstacle_reference(torch.zeros(5), target, roi, 1, 0.).tolist() == [-1., 1., 0., 0., .5]
    with pytest.raises(ValueError, match="Nonfinite"):
        signal_counts(ref, observed * math.inf, target > 0)
    with pytest.raises(ValueError, match="Unaligned"):
        obstacle_reference(target, target, roi[:2], 1, 1.)


@pytest.mark.parametrize("scale", [0, 3, -1, float("inf"), 131072])
def test_invalid_initial_scale_rejected(scale):
    with pytest.raises(ValueError, match="power of two"):
        GradientWindow([torch.zeros(1)], amp=False, schedule="warmup", init_scale=scale)


@pytest.mark.gpu
def test_scale_reduces_overflow_but_can_round_a_small_derivative_to_zero():
    if not torch.cuda.is_available():
        pytest.skip("CUDA half precision required")
    p = torch.tensor([1., 1.], device="cuda:0", requires_grad=True)
    for scale in (65536, 64, 32):
        w = GradientWindow([p], amp=True, schedule="warmup", init_scale=scale, capture_unscaled=True)
        # 2^-30 * 64 is the smallest positive half subnormal; half of it rounds to even zero.
        loss = (p.half().float() * p.new_tensor([1., 2.0 ** -30])).sum()
        grad, = torch.autograd.grad(w.scaler.scale(loss), p)
        row = w.add(0, (grad,), bool(torch.isfinite(grad).all()))
        assert row["scale"] == scale
        if scale == 65536:
            assert row["status"] == "overflow" and row["next_scale"] == 32768
            assert w.unscaled is None
        else:
            assert row["status"] == "ok" and row["next_scale"] == scale
            assert w.unscaled.tolist() == [1., 2.0 ** -30 if scale == 64 else 0.]
    assert p.grad is None and p.tolist() == [1., 1.]
