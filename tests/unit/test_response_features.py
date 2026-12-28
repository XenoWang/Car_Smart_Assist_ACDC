"""Hand-computed classifier projections and layer-local sampling contracts."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _response_features import decompose, extract


def example():
    w = np.zeros((9, 2))
    b = np.zeros(9)
    w[3] = [3, 4]
    w[8] = [-1, 2]
    b[3], b[8] = -2, 1
    z = np.zeros(9)
    z[3], z[8] = 3, 6
    return dict(vector=[-1, 2], weights=w, bias=b, logits=z, category=3)


def test_probability_and_margin_keep_direction_and_bias_separate():
    # True dot = -3 + 8. Obstacle dot = 1 + 4. Only the biases separate them.
    r = decompose(**example())
    assert r["norm"] == pytest.approx(math.sqrt(5))
    assert r["rms"] == pytest.approx(math.sqrt(2.5))
    assert r["cosine"] == pytest.approx(1 / math.sqrt(5))
    assert (r["projection"], r["weight_norm"], r["logit"]) == (5, 5, 3)
    assert r["score"] == pytest.approx(1 / (1 + math.exp(-3)))
    assert (r["winner"], r["rival"]) == (8, 8)
    assert r["margin_projection"] == 0 and r["margin_bias"] == r["margin"] == -3
    json.dumps(r, allow_nan=False)


def test_zero_feature_and_zero_weight_have_no_angle():
    e = example()
    assert decompose(**(e | dict(vector=[0, 0], logits=e["bias"])))["cosine"] is None
    z = np.zeros(9)
    z[8] = 6
    assert decompose(**(e | dict(category=6)))["cosine"] is None
    with pytest.raises(ValueError, match="reconstruct"):
        decompose(**(e | dict(logits=z)))


@pytest.mark.parametrize("change", [
    dict(vector=[1]), dict(vector=[1, math.inf]), dict(logits=np.zeros(8)),
    dict(bias=np.zeros(9)), dict(category=5), dict(weights=np.zeros((9, 3))),
])
def test_invalid_or_swapped_readouts_fail(change):
    with pytest.raises(ValueError):
        decompose(**(example() | change))


def test_three_strides_do_not_share_weights_or_sample_the_wrong_row():
    # At 8/16/32 the nearest center to (28,28) is (28,28)/(24,24)/(16,16).
    # A chosen box at the last site has perfect IoU on each level.
    gt = [20, 20, 36, 36]
    xy = np.array([(x, y) for s in (8, 16, 32)
                   for y in range(s // 2, 1152, s) for x in range(s // 2, 1152, s)])
    boxes = np.zeros((27216, 4))
    refs = {0: {"levels": {}}}
    maps, raw, branches = [], [], []
    for i, (width, end, first) in enumerate(
        [(144, 20735, 435), (72, 25919, 20809), (36, 27215, 25920)]
    ):
        step = str(1152 // width)
        refs[0]["levels"][step] = dict(best=end, center=first, local=end if i else None)
        boxes[end] = gt
        conv = torch.nn.Conv2d(1, 9, 1)
        with torch.no_grad():
            conv.weight.zero_()
            conv.weight[6].fill_(i + 1)
            conv.bias.zero_()
        feature = torch.zeros(1, 1, width, width)
        feature[0, 0, -1, -1] = 2
        logits = torch.zeros(1, 73, width, width)
        logits[0, 70, -1, -1] = 2 * (i + 1)
        maps.append(feature)
        raw.append(logits)
        branches.append([conv])
    args = dict(maps=maps, raw=raw, head=SimpleNamespace(cv3=branches),
                targets=[dict(raw_id=0, class_id=6, box=gt)], spatial=refs, boxes=boxes, xy=xy)
    result = extract(**args)[0]
    assert [result[s]["best"]["logit"] for s in ("8", "16", "32")] == [2, 4, 6]
    assert result["8"]["local"] is None and result["32"]["local"]["iou"] == 1
    assert result["16"]["center"]["xy"] == [24, 24]
    assert result["16"]["center"]["logit"] == 0
    refs[0]["levels"]["16"]["best"] = 20735
    with pytest.raises(ValueError, match="wrong layer"):
        extract(**args)
