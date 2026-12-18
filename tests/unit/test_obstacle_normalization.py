"""Independent arithmetic and isolation checks. No model, training loop or data files."""
import pytest
import torch
from torch import nn

from car_smart_assist.config.detection import yolo_model_selection_contract
from car_smart_assist.data.night_mix_training import night_mix_identity
from car_smart_assist.perception.joint_yolo import JointDetectionLoss, MaskedClassificationLoss
from car_smart_assist.perception.obstacle_normalization import obstacle_multipliers
from car_smart_assist.perception.yolo_training import require_model_selection_contract


def config(mode=None):
    opts = dict(arm="external", receipt="accepted.json", receipt_sha256="a"*64, intake="intake.json")
    if mode is not None:
        opts["obstacle_normalization"] = mode
    return dict(night_mix_v2=opts, train={"batch": 4}, inference=dict(imgsz=1152, iou=.5, max_det=100))


def test_default_and_resume_identity():
    manifest = dict(joint_supervision=True, known_class_count=8, source_weights={}, valid_roi_ids=[1])
    before, full, capped = [yolo_model_selection_contract(config(k), manifest)
                            for k in (None, "original_v1", "original_capped_v1")]
    assert before["joint_selection"]["night_mix_v2"] == {
        "adapter": 1, "arm": "external", "receipt_sha256": "a"*64, "extra_obstacle_supervision": False}
    assert full["joint_selection"]["night_mix_v2"]["obstacle_normalization"] == "original_v1"
    assert "batching" not in capped["joint_selection"]["night_mix_v2"]
    require_model_selection_contract({"model_selection_contract": full}, full)
    for saved, wanted in ((before, full), (full, before), (capped, full), (full, capped)):
        with pytest.raises(ValueError, match="contract"):
            require_model_selection_contract({"model_selection_contract": saved}, wanted)


@pytest.mark.parametrize("bad", [None, "", True, 2, "off", "other", "original_v2"])
def test_unknown_modes_must_not_silently_enable_or_disable(bad):
    cfg = config()
    cfg["night_mix_v2"]["obstacle_normalization"] = bad
    with pytest.raises(ValueError):
        night_mix_identity(cfg)


def test_no_standalone_normalization():
    with pytest.raises(ValueError, match="night_mix_v2"):
        night_mix_identity({"obstacle_normalization": "original_v1"})


@pytest.mark.parametrize("values,extras,road,expected", [
    ([0., 0., 0., 0.], [0, 1, 0, 0], [1, 0, 0, 0], [.75, 1., 1., 1.]),
    ([.25, .5, .25, 1.], [0, 0, 0, 1], [1, 0, 1, 0], [1.5, 1., 1.5, 1.]),
    ([.5, 1.], [0, 1], [1, 0], [.75, 1.]),
    ([.75, .5], [0, 0], [0, 1], [1., 1.]),
    ([0., 1.], [1, 1], [0, 0], [1., 1.]),
])
def test_hand_coefficients_for_floor_tail_and_multiple_sources(values, extras, road, expected):
    scores = torch.tensor(values, requires_grad=True).reshape(-1, 1, 1)
    for mode in ("original_v1", "original_capped_v1"):
        factor = obstacle_multipliers(scores, torch.tensor(extras).bool(), torch.tensor(road).bool(), mode)
        assert not factor.requires_grad
        torch.testing.assert_close(factor, torch.tensor(expected), rtol=0, atol=0)


def test_impossible_overlap_is_rejected():
    with pytest.raises(ValueError, match="obstacle source"):
        obstacle_multipliers(torch.ones(2, 1, 9), torch.tensor([True, False]),
                             torch.tensor([True, False]), "original_v1")


class Assigned(nn.Module):
    def forward(self, targets):
        return None, None, targets, targets.sum(-1) > 0, None


class LinearBoxes(nn.Module):
    """One scalar per position and component with independently known derivatives."""
    fail = False

    def forward(self, left, right, anchors, boxes, scores, denominator, active):
        if self.fail:
            raise RuntimeError("box sentinel")
        weights = scores.sum(-1) * active
        return (left * weights).sum() / denominator, (right * weights).sum() / denominator


class Toy:
    def __init__(self):
        self.assigner = Assigned()
        self.bce = MaskedClassificationLoss(True)
        self.bbox_loss = LinearBoxes()

    def __call__(self, features, batch):
        x = features[0].squeeze(2).transpose(1, 2)
        _, _, target, fg, _ = self.assigner(batch["scores"])
        d = max(target.sum(), 1)
        classification = self.bce(x[:, :, 2:], target).sum() / d
        if fg.any():
            box, dfl = self.bbox_loss(x[:, :, 0], x[:, :, 1], None, None, target, d, fg)
        else:
            box = dfl = x.new_zeros(())
        return len(x) * torch.stack((box, classification, dfl))


def fixture(mode):
    loss = object.__new__(JointDetectionLoss)
    loss.require_mix, loss.obstacle_class = True, 8
    loss.obstacle_normalization = mode
    loss.base = Toy()
    x = torch.zeros(4, 11, 1, 3, requires_grad=True)
    scores = torch.zeros(4, 3, 9)
    # Two original images have a total of 1. Two extras add six: full coefficient 4/7,
    # original-only coefficient 2/1. Full compensation is 3.5, with a capped alternative of 2.
    scores[0, 0, 8] = .25
    scores[1, 0, 5] = .75
    scores[2:, :, 0] = 1.
    batch = dict(scores=scores, night_mix_extra=torch.tensor([False, False, True, True]),
                 class_supervision=torch.tensor([[False]*8+[True]] + [[True]*8+[False]]*3),
                 obstacle_roi=torch.tensor([[[0, 1, 0]]] + [[[1, 1, 1]]]*3),
                 source_loss_weight=torch.tensor([4., 1., 1., 1.]))
    return loss, x, batch


@pytest.mark.parametrize("mode,road_rate", [(None, 4/7), ("original_v1", 2.), ("original_capped_v1", 8/7)])
def test_actual_gradients_are_local_to_obstacle_terms(mode, road_rate):
    task, x, batch = fixture(mode)
    before = batch["scores"].clone()
    value = task([x], batch)
    grad, = torch.autograd.grad(value.sum(), x)
    # First anchor is positive outside ROI; second is valid background; last is ignored.
    torch.testing.assert_close(grad[0, 10, 0], torch.tensor([road_rate, 2*road_rate, 0.]))
    assert grad[0, 2, 0, 0].item() == pytest.approx(2 * 4/7)
    assert grad[1, 10, 0, 0].item() == pytest.approx(.5 * 4/7)
    assert grad[1, 7, 0, 0].item() == pytest.approx(-.25 * 4/7)
    assert not grad[2:, 10].any()
    for plane in (0, 1):
        assert grad[0, plane, 0, 0].item() == pytest.approx(.25 * road_rate)
        assert grad[1, plane, 0, 0].item() == pytest.approx(.75 * 4/7)
        torch.testing.assert_close(grad[2:, plane], torch.full((2, 1, 3), 4/7))
    assert torch.equal(batch["scores"], before)
    assert not task.base.assigner._forward_hooks and not task.base.bbox_loss._forward_pre_hooks
    assert task.base.bce.weights is task.base.bce.valid is task.base.bce.blocked is None


def test_background_only_and_cleanup_after_error():
    task, x, batch = fixture("original_v1")
    task.base.bbox_loss.fail = True
    with pytest.raises(RuntimeError, match="box sentinel"):
        task([x], batch)
    assert task.base.bce.weights is task.base.bce.valid is task.base.bce.blocked is None
    assert not task.base.assigner._forward_hooks and not task.base.bbox_loss._forward_pre_hooks
    batch["scores"].zero_()
    loss = task([x], batch)
    grad, = torch.autograd.grad(loss.sum(), x)
    assert grad[0, 10, 0, 1].item() == 4.0
    assert not grad[0, 10, 0, [0, 2]].any() and not grad[2:, 10].any()
    assert not task.base.assigner._forward_hooks
    with torch.no_grad():
        original = {k: v for k, v in batch.items() if k != "night_mix_extra"}
        task.base.bbox_loss.fail = False
        assert torch.equal(task([x], original), fixture(None)[0]([x], original))


def test_mixed_order_and_no_obstacle_batches():
    task, x, batch = fixture("original_v1")
    order = [2, 1, 3, 0]
    g, = torch.autograd.grad(task([x], {k: v[order] for k, v in batch.items()}).sum(), x)
    assert not g[[0, 2], 10].any() and g[3, 10, 0, 1].item() == 4.
    for keep in ([0, 1], [1, 2, 3], [2, 3]):
        part = {k: v[keep] for k, v in batch.items()}
        current = task([x[keep]], part)
        baseline = fixture(None)[0]([x[keep]], part)
        assert torch.equal(current, baseline)


@pytest.mark.parametrize("source", ["args", "box"])
def test_incompatible_loss_interface_fails_closed(source):
    task, x, batch = fixture("original_v1")

    def changed(module, args):
        if source == "args":
            return args[:4] + (args[4].clone(),) + args[5:]
        raise ValueError("unexpected box operation")

    hook = task.base.bbox_loss.register_forward_pre_hook(changed)
    try:
        err = RuntimeError if source == "args" else ValueError
        with pytest.raises(err, match="box loss interface|unexpected box operation"):
            task([x], batch)
        # Caller-owned hooks survive both failures. Our transient hooks do not.
        assert len(task.base.bbox_loss._forward_pre_hooks) == 1
        assert not task.base.assigner._forward_hooks
        assert task.base.bce.valid is task.base.bce.weights is task.base.bce.blocked is None
    finally:
        hook.remove()
