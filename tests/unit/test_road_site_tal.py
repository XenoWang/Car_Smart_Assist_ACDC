"""Independent clipping, original-ID and isolated BCE gradient controls."""

import json
import math

import numpy as np
import pytest
import torch

import _road_site_tal as sites


def maps():
    layers = [torch.zeros(1, 73, h, w) for h, w in ((72, 144), (36, 72), (18, 36))]
    layers[0][0, 72, 0, 0] = math.log(3)
    layers[1][0, 72, 0, 0] = -math.log(3)
    return layers


def obstacles():
    # The horizontal crop is [410,1638). IDs 0 and 2 touch but do not enter.
    return [{"class_id": 8, "box": b} for b in (
        [400, 240, 410, 250], [408, 200, 425, 230], [1638, 240, 1640, 260],
        [410, 205, 450, 245], [1610, 800, 1700, 840],
    )]


def test_visible_clip_is_half_open_and_keeps_partial_competitors():
    targets = obstacles()
    _, clipped, ids, states = sites._visible(targets, "local")
    assert ids == [1, 3, 4]
    assert states == ["outside", "partial", "outside", "full", "partial"]
    assert [r["box"] for r in clipped] == [[410, 205, 425, 230], [410, 205, 450, 245],
                                           [1610, 800, 1638, 819]]
    assert targets == obstacles()
    _, full, ids, states = sites._visible(targets, "full")
    assert full == targets and ids == list(range(5)) and states == ["full"] * 5
    for bad in ([0, 0, 0, 1], [-1, 2, 6, 7], [400, 200, float("nan"), 256]):
        with pytest.raises(ValueError):
            sites._visible([dict(class_id=8, box=bad)], "local")


@pytest.mark.parametrize("absent", [[], obstacles()[:1]])
@torch.inference_mode()
def test_empty_views_keep_the_supervised_background(monkeypatch, absent):
    # Exercise the real projection, indexing, ROI sampling and BCE. The
    # integration runner separately checks the vendor's empty-label tensors.
    monkeypatch.setattr(sites, "_no_gt", lambda *args: None)
    roi = np.zeros((1024, 2048), bool)
    roi[209, 414] = True  # local stride 8 first center → native nearest neighbour
    points = sites.assign_sites(maps(), absent, roi, "local",
                                [(0, None), (10368, None), (0, None)], [])
    json.dumps(points, allow_nan=False)
    assert points["visible_ids"] == points["targets"] == points["swaps"] == []
    assert points["outside"] == ([0] if absent else [])
    valid, ignored, repeat = points["points"]
    assert repeat == valid and valid["owner"] is None and not valid["foreground"]
    assert valid["center"] == [4, 4] and valid["roi"] and valid["soft"] == 0
    assert valid["actual_grad"] == pytest.approx(.75) and valid["direction"] == "down"
    assert ignored["score"] == pytest.approx(.25) and ignored["center"] == [8, 8]
    assert ignored["direction"] == "ignored" and ignored["actual_grad"] == 0
    roi[:] = False
    none = sites.assign_sites(maps(), absent, roi, "local", [(0, None)], [])
    assert none["points"][0]["actual_grad"] == 0 and not none["points"][0]["valid"]


def test_id_remapping_and_both_gradient_signs_under_inference(monkeypatch):
    layers = maps()
    layers[0].requires_grad_(True)
    roi = np.zeros((1024, 2048), bool)

    def snapshot(inputs, targets, mask, view, requests, pairs):
        # A controlled conflict. IDs 1 and 3 in the native frame are the
        # first two visible targets. GT 3 wins at the fragment location.
        assert len(targets) == 3 and targets[0]["box"] == [410, 205, 425, 230]
        assert requests == [(0, 0), (10368, 1)]
        assert pairs == [(0, 10368, 1)]
        return dict(
            targets=[dict(gt=i, positive_ids=[10368] if i == 1 else []) for i in range(3)],
            points=[
                dict(anchor=0, gt=0, contenders=[0, 1], owner=1, score=.75, soft=.25,
                     roi=False, valid=True, bce_grad=.5, direction="down"),
                dict(anchor=10368, gt=1, contenders=[1], owner=1, score=.25, soft=.875,
                     roi=False, valid=True, bce_grad=-.625, direction="up"),
            ],
            swaps=[dict(
                gt=1, target=dict(gt=1, positive_ids=[0, 10368]),
                fragment=dict(anchor=0, gt=1, contenders=[0, 1], owner=1, score=.25, soft=.75,
                              roi=False, valid=True, bce_grad=-.5, direction="up"),
                complete=dict(anchor=10368, gt=1, contenders=[1], owner=1, score=.75, soft=.5,
                              roi=False, valid=True, bce_grad=.25, direction="down"),
            )],
        )

    monkeypatch.setattr(sites.tal, "assign", snapshot)
    with torch.inference_mode():
        result = sites.assign_sites(layers, obstacles(), roi, "local",
                                    [(np.int64(0), 1), (10368, 3)], [(0, 10368, 3)])
        assert torch.is_inference_mode_enabled()
    assert layers[0].grad is None and layers[0].requires_grad
    assert result["outside"] == [0, 2] and result["visible_ids"] == [1, 3, 4]
    assert [r["gt"] for r in result["targets"]] == [1, 3, 4]
    a, b = result["points"]
    assert a["gt"] == 1 and a["owner"] == 3 and a["contenders"] == [1, 3]
    assert a["visibility"] == "partial" and b["visibility"] == "full"
    assert [a["actual_grad"], b["actual_grad"]] == pytest.approx([.5, -.625])
    pair, = result["swaps"]
    assert pair["gt"] == pair["target"]["gt"] == pair["fragment"]["owner"] == 3
    assert pair["fragment"]["contenders"] == [1, 3]
    assert pair["target"]["positive_ids"] == [0, 10368]
    assert pair["fragment"]["actual_grad"] == pytest.approx(-.5)
    assert pair["complete"]["actual_grad"] == pytest.approx(.25)


def test_unavailable_native_targets_and_mislabeled_gradients_are_rejected():
    layers = maps()
    roi = np.zeros((1024, 2048), bool)
    for req, swaps in [([(0, 0)], []), ([], [(0, 1, 2)]), ([(13608, None)], []),
                       ([(0, True)], []), ([(0, -1)], [])]:
        with pytest.raises(ValueError):
            sites.assign_sites(layers, obstacles(), roi, "local", req, swaps)
    with pytest.raises(ValueError):
        sites.assign_sites(layers, [], roi.astype(np.uint8), "full", [], [])
    point = dict(anchor=0, score=.75, soft=0., valid=True, roi=True, bce_grad=-.75, direction="up")
    with pytest.raises(AssertionError):
        sites._gradients(layers, dict(points=[point], swaps=[]))
