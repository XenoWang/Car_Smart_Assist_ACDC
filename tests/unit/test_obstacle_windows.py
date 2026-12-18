"""Hand-derived controls for loss restoration, clipping, overflow and shared directions."""
import math

import pytest
import torch

from _obstacle_windows import GradientWindow, accumulation, alignment, retained
from car_smart_assist.perception.joint_yolo import MaskedClassificationLoss
from car_smart_assist.perception.obstacle_normalization import obstacle_multipliers


def test_first_epoch_boundaries_and_carry():
    # From batch 52 the target is two. Batch 154 is pending when the target becomes three.
    # The first three-batch window therefore spans 154..156 inclusive.
    p = torch.tensor(9.0, requires_grad=True)
    w = GradientWindow([p], amp=False, schedule="warmup")
    rows = []
    for i in range(515):
        result = w.add(i, (torch.tensor(1.0),), True)
        if result is not None:
            rows.append(result)
    assert len(rows) == 192
    assert [(r["start"], r["end"], r["norm"]) for r in rows[101:104]] == [
        (150, 151, 2.0), (152, 153, 2.0), (154, 156, 3.0)
    ]
    assert (rows[-1]["start"], rows[-1]["end"]) == (508, 513)
    assert w.tail()["pending"] == 1 and w.tail()["finite"]
    assert p.item() == 9.0 and p.grad is None
    assert accumulation(1545, "warmup") == 16
    with pytest.raises(ValueError, match="out-of-order"):
        w.add(516, (torch.tensor(1.0),), True)
    with pytest.raises(ValueError):
        accumulation(-1, "warmup")


def test_global_clip_after_sum_counts_other_layers_and_keeps_partial_tail():
    p, q = torch.tensor([7.0]), torch.tensor([-3.0])
    w = GradientWindow([p, q], amp=False, schedule="steady")
    # Two large opposite contributions cancel. Separate per-batch clipping would change the sum.
    first = torch.tensor([32.0])
    for i in range(15):
        assert w.add(i, (first if i == 0 else torch.zeros(1), torch.zeros(1)), True) is None
    row = w.add(15, (torch.tensor([-20.0]), torch.tensor([16.0])), True)
    assert row["norm"] == 20.0
    assert row["factor"] == pytest.approx(0.5, rel=1e-6)
    assert row["post_norm"] == pytest.approx(10.0, rel=1e-6)
    assert first.item() == 32.0
    for i in range(16, 19):
        assert w.add(i, (torch.ones(1), torch.zeros(1)), True) is None
    assert w.tail() == dict(start=16, pending=3, finite=True, first_bad=None, scale=1.0)


def test_restored_source_can_be_weakened_again_by_unrelated_norm():
    # One original row, one new traffic row. Original target mass is one, mixed mass four.
    scores = torch.zeros(2, 3, 9)
    scores[0, 0, 8], scores[1, :, 0] = 1, 1
    extra = torch.tensor([False, True])
    factors = obstacle_multipliers(scores, extra, ~extra, "original_v1")
    layer = MaskedClassificationLoss()
    layer.valid = torch.zeros_like(scores, dtype=torch.bool)
    layer.valid[0, :, 8] = True
    layer.blocked = torch.zeros_like(layer.valid)
    layer.blocked[1, :, 8] = True
    layer.weights = torch.ones(2, 1, 9)
    layer.weights[0, 0, 8] = 4 * factors[0]
    logits = torch.zeros_like(scores, requires_grad=True)
    # Class gain 1/2, batch 2, divisor 4. For an original positive at logit zero,
    # sigmoid(0)-1 = -1/2. With no donor and original weight four the derivative is -1.
    loss = layer(logits, scores).sum() / 4
    gradient, = torch.autograd.grad(loss, logits)
    assert gradient[0, :, 8].tolist() == [-1.0, 1.0, 1.0]
    assert gradient[1, :, 8].tolist() == [0.0, 0.0, 0.0]
    assert gradient[1, 0, 0].item() == -0.125
    # Same original signal with and without unrelated parameters. Include them in the clip.
    x = gradient[0, 0, 8]
    factors = []
    for traffic in (0.0, math.sqrt(399.0)):
        w = GradientWindow([x, x], amp=False, schedule="warmup")
        row = w.add(0, (x, torch.tensor(traffic)), True)
        factors.append(row["factor"])
    assert retained(factors[1], factors[0]) == pytest.approx(0.5, rel=1e-6)
    assert retained(0.0, 1.0) == 0
    assert retained(1.0, 0.0) is None
    with pytest.raises(ValueError):
        retained(float("nan"), 1.0)


def test_projection_strength_and_cancellation():
    road = torch.tensor([2.0, 0.0])
    extra = torch.tensor([-3.0, 4.0])
    pair = alignment(road, extra)
    assert pair["cosine"] == pytest.approx(-0.6)
    assert pair["projection"] == pytest.approx(-1.5)
    assert alignment(road / 2, extra / 2)["projection"] == pair["projection"]
    assert alignment(road, -road)["projection"] == -1.0
    assert alignment(road + road, extra - extra)["status"] == "zero"
    assert alignment(road, road * float("inf"))["status"] == "nonfinite"
    with pytest.raises(ValueError, match="Unaligned"):
        alignment(road, extra[:1])


@pytest.mark.gpu
def test_half_overflow_backoff_then_recovery_without_update():
    if not torch.cuda.is_available():
        pytest.skip("CUDA half precision required")
    p = torch.tensor(2.0, device="cuda:0", requires_grad=True)
    w = GradientWindow([p], amp=True, schedule="warmup")
    # The derivative crosses half storage. 65536 exceeds 65504, 32768 is representable.
    for i in range(2):
        loss = p.half().float()
        g, = torch.autograd.grad(w.scaler.scale(loss), p)
        row = w.add(i, (g,), bool(torch.isfinite(g)))
        if i == 0:
            assert row["status"] == "overflow" and row["first_bad"] == 0
            assert (row["scale"], row["next_scale"]) == (65536.0, 32768.0)
        else:
            assert row["status"] == "ok" and row["norm"] == row["post_norm"] == 1.0
            assert row["scale"] == row["next_scale"] == 32768.0
    assert p.item() == 2 and p.grad is None
