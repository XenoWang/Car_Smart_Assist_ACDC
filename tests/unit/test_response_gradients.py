"""Hand-computable frozen branch directions. No vendor imports or model calls."""

import json
import math

import pytest
import torch
from _response_gradients import _decode, _losses, _moments, _summary, compare_gradients


def test_unrounded_decode_preserves_side_and_bin_order():
    # Uniform scores: 7.5 cells. At the second location only bins 1, 3, 4, 7
    # remain, defining a rectangle relative to its own center.
    z = torch.zeros(2, 4, 16)
    z[1].fill_(-1000)
    z[1, range(4), [1, 3, 4, 7]] = 0
    decoded = _decode(z, torch.tensor([[8.5, 10.5], [4.5, 6.5]]))
    torch.testing.assert_close(decoded, torch.tensor([[1., 3., 16., 18.], [3.5, 3.5, 8.5, 13.5]]))


def test_fixed_positive_only_traffic_and_common_denominator():
    # Two independent soft positives in the motorcycle channel. The
    # unannotated obstacle channel would dominate if mistakenly included.
    x = torch.zeros(2, 73)
    x[:, 72] = 50
    x.requires_grad_()

    def check_box_inputs(reg, decoded, centers, gt, scores, denominator, foreground):
        assert reg.shape == (1, 2, 64) and scores.shape == (1, 2, 8)
        assert foreground.tolist() == [[True, True]]
        assert scores.sum(-1).tolist() == [[0.25, 0.75]]
        assert gt.tolist() == [[[2, 3, 5, 8], [2, 3, 5, 8]]]
        assert denominator == 4
        return reg.new_tensor(0.25), reg.new_tensor(0.5)

    terms, _ = _losses(check_box_inputs, x, x.new_zeros((2, 2)), x.new_tensor([2, 3, 5, 8]),
                       3, x.new_tensor([0.25, 0.75]), 4)
    assert [v.item() for v in terms] == pytest.approx([2 * math.log(2), math.log(2) / 4, 1.875, 0.75])
    full, = torch.autograd.grad(terms[0], x, retain_graph=True)
    true, = torch.autograd.grad(terms[1], x)
    assert full[:, 67].tolist() == true[:, 67].tolist() == [1 / 32, -1 / 32]
    assert full[:, 70].tolist() == [1 / 16, 1 / 16]
    assert not true[:, 70].any() and not full[:, 72].any() and not full[:, :64].any()
    assert x.grad is None


def test_class_and_true_only_can_give_opposite_directions_on_one_shared_input():
    x = torch.tensor([1., 1.], requires_grad=True)
    # Classification (3,4), true-only (-3,0), combined regression (1,1).
    terms = (3 * x[0] + 4 * x[1], -3 * x[0], x[0] - x[1], 2 * x[1])
    vectors = _moments(terms, x)
    assert vectors["classification"] == [25, 2, 7]
    assert vectors["true_class"] == [9, 2, -3]
    row = _summary([dict(**vectors, count=1, bce=7, true_bce=1, ciou=1, dfl=2)])
    assert row["classification"]["cosine"] == pytest.approx(7 / math.sqrt(50))
    assert row["classification"]["conflict"] is False
    assert row["true_class"]["cosine"] == pytest.approx(-1 / math.sqrt(2))
    assert row["true_class"]["conflict"] is True
    assert x.grad is None and _moments(terms, x) == vectors


def test_concatenation_is_not_an_average_and_absence_is_not_orthogonality():
    positive = dict(count=1, bce=1, true_bce=0.5, ciou=1, dfl=2,
                    classification=(1, 1, 1), true_class=(0, 1, 0))
    negative = dict(count=2, bce=2, true_bce=0.2, ciou=2, dfl=1,
                    classification=(9, 4, -6), true_class=(0, 4, 0))
    row = _summary([positive, negative])
    assert (row["count"], row["bce"], row["ciou"], row["dfl"]) == (3, 3, 3, 3)
    assert row["classification"]["cosine"] == pytest.approx(-5 / math.sqrt(50))
    assert row["true_class"]["class_norm"] == 0 and row["true_class"]["dot"] == 0
    assert row["true_class"]["cosine"] is row["true_class"]["conflict"] is None
    assert _summary([])["classification"]["dot"] is None
    with pytest.raises(ValueError, match="moment"):
        _summary([positive | {"classification": (1, 1, 2)}])
    with pytest.raises(ValueError, match="moment"):
        _summary([positive | {"classification": (1, math.inf, 0)}])


def test_unassigned_target_and_fail_closed_inputs():
    shared = [torch.zeros(1, 1, n, n, requires_grad=True) for n in (144, 72, 36)]
    raw = [x.expand(1, 73, -1, -1) for x in shared]
    target = dict(raw_id=0, class_id=6, box=[0, 0, 4, 4])
    row = dict(raw_id=0, class_id=6, points=[])
    data = dict(shared=shared, raw=raw, targets=[target], assignments=[row], gain=0.9, denominator=1)
    output = compare_gradients(**data)[0]
    json.dumps(output, allow_nan=False)
    assert set(output) == {"8", "16", "32", "all"}
    assert all(r["count"] == 0 and r["true_bce"] is None for r in output.values())
    assert all(r["classification"]["conflict"] is None for r in output.values())
    point = dict(stride=16, anchor=0)
    for bad in (
        dict(denominator=0), dict(denominator=math.nan), dict(gain=1),
        dict(shared=[shared[0]] * 3), dict(raw=[a.detach() for a in raw]),
        dict(assignments=[]), dict(assignments=[row | {"class_id": 3}]),
        dict(assignments=[row | {"points": [point]}]),
        dict(assignments=[row | {"points": [point, point]}]),
    ):
        with pytest.raises(ValueError):
            compare_gradients(**(data | bad))
