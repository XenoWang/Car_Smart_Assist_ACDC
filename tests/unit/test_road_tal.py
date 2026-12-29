"""Frozen TAL diagnostics. No vendor imports or model execution in these fixtures."""

import json
import math

import numpy as np
import pytest
import torch

from _road_tal import _audit, _decode, _exchange, _index, _measure, _project


def test_dfl_edges_stride_boundaries_and_native_unclipped_prediction():
    maps = [torch.zeros(1, 73, h, w) for h, w in ((72, 144), (36, 72), (18, 36))]
    # Four sharply concentrated categorical distributions: 1, 2, 3, 4 bins.
    for edge in range(4):
        maps[1][0, 16 * edge + edge + 1, 0, 1] = 100
    maps[1][0, 72, 0, 1] = math.log(3)
    centers, stride, boxes, scores = _decode(maps)
    ix = [0, 10367, 10368, 10369, 12959, 12960, 13607]
    assert centers[ix].tolist() == [
        [4, 4], [1148, 572], [8, 8], [24, 8], [1144, 568], [16, 16], [1136, 560]
    ]
    assert stride[ix].tolist() == [8, 8, 16, 16, 16, 32, 32]
    assert boxes[10369].tolist() == [8, -24, 72, 72]
    assert boxes[0].tolist() == [-56, -56, 64, 64]  # uniform distribution, 7.5 cells
    assert scores[10369].tolist() == pytest.approx([.5] * 8 + [.75])
    assert scores[10368, 8] == .5
    with pytest.raises(ValueError):
        _decode(maps[::-1])
    maps[2][0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        _decode(maps)


def test_project_real_window_scale_and_sample_nearest_not_box_center():
    roi = np.zeros((1024, 2048), bool)
    roi[209, 414] = True  # floor(4 * 1228 / 1152) = 4, then add (410,205)
    roi[14, 14] = True  # floor(8 * 2048 / 1152) = 14
    gt = [{"box": [410, 205, 1024, 512], "class_id": 8}]
    boxes, local = _project(gt, roi, "local")
    np.testing.assert_allclose(boxes, [[0, 0, 576, 288]])
    assert local[4, 4] and not local[8, 8]
    boxes, full = _project(gt, roi, "full")
    np.testing.assert_allclose(boxes, [[230.625, 115.3125, 576, 288]])
    assert full[8, 8] and not full[4, 4]
    with pytest.raises(ValueError):
        _project(gt, roi.astype(np.uint8), "full")
    with pytest.raises(ValueError):
        _project(gt, roi, "central")
    with pytest.raises(ValueError):
        _project([dict(gt[0], box=[409, 205, 1024, 512])], roi, "local")
    with pytest.raises(ValueError):
        _project([dict(gt[0], class_id=7)], roi, "local")


def test_swap_is_independent_and_preserves_every_other_cell_and_class():
    scores = torch.zeros(4, 9)
    scores[:, 8] = torch.tensor([.25, .125, .75, .5])
    scores[:, 0] = torch.arange(4) / 4
    first = _exchange(scores, 0, 2)
    second = _exchange(scores, 0, 1)
    assert first[:, 8].tolist() == [.75, .125, .25, .5]
    assert second[:, 8].tolist() == [.125, .25, .75, .5]
    assert scores[:, 8].tolist() == [.25, .125, .75, .5]
    assert torch.equal(first[:, :8], scores[:, :8]) and torch.equal(second[:, :8], scores[:, :8])
    with pytest.raises(ValueError):
        _exchange(scores, 0, 0)
    for idx in (-1, True, 4, 2.5, None):
        with pytest.raises(ValueError):
            _index(idx, 4)


class Recorded:
    """A hand-authored assignment snapshot, including a zero-score foreground."""

    def select_topk_candidates(self):
        # Ten selected per GT, including zero alignment ties.
        return torch.tensor([[[1] * 10 + [0] * 2] * 2], dtype=torch.float32)

    def get_pos_mask(self):
        self.select_topk_candidates()
        pre = torch.zeros(1, 2, 12)
        pre[0, 0, [0, 1, 3]] = 1
        pre[0, 1, 1] = 1
        metric, quality = torch.zeros_like(pre), torch.zeros_like(pre)
        metric[0, 0, :2] = torch.tensor([.5, 1 / 8192])
        metric[0, 1, 1] = 1 / 128
        quality[0, 0, :2] = torch.tensor([1., .25])
        quality[0, 1, 1] = .5
        return pre, metric, quality

    def __call__(self, scores, decoded, centers, labels, gt, valid):
        _, metric, _ = self.get_pos_mask()
        metric.zero_()  # the observed pre-normalization metric must survive this
        foreground = torch.zeros(1, 12, dtype=torch.bool)
        foreground[0, [0, 1, 3]] = True
        owner = torch.zeros(1, 12, dtype=torch.long)
        owner[0, 1] = 1
        soft = torch.zeros(1, 12, 9)
        soft[0, 0, 8] = 1.
        soft[0, 1, 8] = .5 / (1 + 128e-9)
        return torch.full_like(owner, 8), gt[0, owner], soft, foreground, owner


def test_positive_override_outside_roi_boundary_tie_and_conflict_owner():
    gt = torch.tensor([[0., 0., 12., 12.], [6., 6., 10., 10.]])
    centers = torch.tensor([[4., 4.], [8., 8.], [12., 4.], [8., 4.]] + [[20., 20.]] * 8)
    ciou = torch.zeros(2, 12)
    ciou[0, :4] = torch.tensor([1., .25, .875, -.25])
    ciou[1, 1] = .5
    mask = torch.zeros(12, dtype=torch.bool)
    mask[2] = True
    boxes = torch.cat((centers - 2, centers + 2), dim=1)
    points = _measure(Recorded(), centers, torch.full((12,), 8), boxes, torch.full((12, 9), .25),
                      gt, ciou, mask, [(0, 0), (1, 0), (1, 1), (2, 0), (3, 0), (2, None), (0, 0)])
    json.dumps(points, allow_nan=False)
    pos, lost, won, edge, zero, road, duplicate = points["points"]
    assert pos == duplicate and pos["positive"] and not pos["roi"] and pos["valid"]
    assert pos["bce_grad"] == -.75 and pos["direction"] == "up"
    assert lost["contenders"] == [0, 1] and lost["candidate"] and not lost["won"]
    assert lost["rank"] == 2 and lost["metric"] == 1 / 8192
    assert won["won"] and won["owner"] == 1 and won["soft"] == pytest.approx(.5)
    assert won["max_metric"] == 1 / 128
    assert edge["ciou"] == .875 and edge["top10"] and not edge["in_gt"] and not edge["candidate"]
    assert edge["metric"] == 0 and edge["rank"] is None and edge["soft"] == 0
    assert zero["foreground"] and zero["won"] and not zero["positive"]
    assert zero["direction"] == "ignored" and not zero["valid"]
    assert road["gt"] is None and road["ciou"] is None and road["owner"] is None
    assert road["direction"] == "down" and road["bce_grad"] == .25
    assert [r["positive_ids"] for r in points["targets"]] == [[0], [1]]


def test_bad_cut_or_misnormalized_scores_cannot_pass():
    inside = torch.ones(1, 12, dtype=torch.bool)
    top = inside.clone()
    top[:, 10:] = False
    metric = torch.arange(12, 0, -1, dtype=torch.float32)[None] / 12
    quality = torch.ones_like(metric)
    owners = torch.zeros(12, dtype=torch.long)
    # Swap a strong member out of the top ten while preserving cardinality.
    bad = top.clone()
    bad[:, [0, 11]] = bad[:, [11, 0]]
    with pytest.raises(AssertionError):
        _audit(inside, bad, bad, metric, quality, bad[0], owners, metric[0])
    with pytest.raises(AssertionError):
        _audit(inside, top, top, metric, quality, top[0], owners, top[0].float())
