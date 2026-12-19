"""Independent loss, sign and target-coverage controls for the night weight comparison."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from _night_weight import matched_boxes, score_signal, weighted_terms
from car_smart_assist.perception.joint_yolo import MaskedClassificationLoss


class BoxTerms(nn.Module):
    def forward(self, iou, dfl, anchor, boxes, scores, divisor, fg):
        weights = scores.sum(-1) * fg
        return ((iou * weights).sum() / divisor, (dfl * weights).sum() / divisor)


def fixture():
    base = SimpleNamespace(assigner=nn.Identity(), bce=MaskedClassificationLoss(), bbox_loss=BoxTerms())
    # Road, added traffic, original traffic. Only the second image gets discounted.
    base.bce.valid = torch.zeros((3, 2, 9), dtype=torch.bool)
    base.bce.valid[0, :, 8] = True
    base.bce.valid[1:, :, :8] = True
    base.bce.blocked = torch.zeros((3, 1, 9), dtype=torch.bool)
    base.bce.blocked[1, 0, 8] = True
    base.bce.weights = torch.ones(3, 1, 9)
    base.bce.weights[0, 0, 8] = 4
    targets = torch.zeros(3, 2, 9)
    targets[0, 0, 8] = targets[1, 0, 0] = targets[2, 0, 5] = 1
    fg = torch.tensor([[True, False]] * 3)
    return base, (None, None, targets, fg, torch.zeros_like(fg, dtype=torch.long))


@pytest.mark.parametrize("mode,fg_gain,bg_gain", [
    ("reference", 1., 1.), ("all95", .95, .95), ("all75", .75, .75), ("all50", .5, .5),
    ("bg75", 1., .75), ("bg50", 1., .5),
])
def test_weight_applied_once_and_after_obstacle_restoration(mode, fg_gain, bg_gain):
    base, data = fixture()
    targets, fg = data[2:4]
    before = targets.clone()
    logits = torch.zeros_like(targets, requires_grad=True)
    box = torch.ones(3, 2, requires_grad=True)
    dist = torch.ones_like(box, requires_grad=True)

    def restoration(module, args):
        # Mimic a pre-existing road gain of three. The donor adapter must not undo it.
        assert args[4] is targets
        weights = targets.clone()
        weights[0, 0, 8] *= 3
        return (*args[:4], weights, *args[5:])

    with weighted_terms(base, torch.tensor([False, True, False]), mode):
        handle = base.bbox_loss.register_forward_pre_hook(restoration)
        try:
            base.assigner(data)
            cells = base.bce(logits, targets)
            loc, distribution = base.bbox_loss(box, dist, None, None, targets, 4., fg)
        finally:
            handle.remove()
    g, h, j = torch.autograd.grad(cells.sum() + loc + 2 * distribution, (logits, box, dist))
    # BCE derivative at zero logit is +0.5 for negatives and -0.5 for hard positives.
    assert g[0, :, 8].tolist() == [-2., 2.]
    assert g[1, :, 8].tolist() == [0., 0.]
    assert g[1, 0, 0].item() == pytest.approx(-.5 * fg_gain)
    assert g[1, 0, 5].item() == pytest.approx(.5 * fg_gain)
    assert g[1, 1, 0].item() == pytest.approx(.5 * bg_gain)
    assert g[2, :, 5].tolist() == [-.5, .5]
    assert h[:, 0].tolist() == pytest.approx([.75, fg_gain / 4, .25])
    assert j[:, 0].tolist() == pytest.approx([1.5, fg_gain / 2, .5])
    assert torch.equal(before, targets) and not h[:, 1].any() and not j[:, 1].any()
    assert base.bbox_loss(box, dist, None, None, targets, 4., fg)[0].item() == .75


def test_empty_and_failure_paths_do_not_leak_weighting():
    base, data = fixture()
    extra = torch.tensor([False, True, False])
    with pytest.raises(RuntimeError, match="Missing box"):
        with weighted_terms(base, extra, "all50"):
            base.assigner(data)
            base.bce(torch.zeros_like(data[2]), data[2])
    with pytest.raises(ValueError, match="Invalid"):
        with weighted_terms(base, extra, "bad"):
            pass
    empty = torch.zeros_like(data[2])
    with weighted_terms(base, extra, "bg50"):
        base.assigner((None, None, empty, data[3] & False, data[4]))
        half = base.bce(empty, empty)
    ordinary = base.bce(empty, empty)
    assert half[1, 1, 0].item() == pytest.approx(.34657359)
    assert ordinary[1, 1, 0].item() == pytest.approx(.69314718)


def test_positive_signal_sign_and_coverage_are_separate():
    mask = torch.tensor([True, True, False, True])
    assert score_signal(torch.tensor([-.25, .5, -9., 0.]), mask).tolist() == [.3125, .25, .5, 1.]
    # Exact areas below, at and above the bucket limits in 960-equivalent coordinates.
    labels = torch.tensor([0, 5, 5, 5])
    boxes = torch.tensor([[0., 0., 1., x] for x in (2, 63, 64, 256)], dtype=torch.float64)
    boxes[:, 3] /= 960**2
    counts, small = matched_boxes(labels, boxes, torch.tensor([1, 1, 3]), 5)
    assert counts == {"all": (3, 2), "lt256": (2, 1), "lt64": (1, 1)}
    assert small["lt64"].tolist() == [True, True, False]
    with pytest.raises(ValueError, match="class mismatch"):
        matched_boxes(labels, boxes, torch.tensor([0]), 5)
    with pytest.raises(ValueError, match="missing target"):
        matched_boxes(labels, boxes, torch.tensor([-1]), 5)
