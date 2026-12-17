"""Boundary, opt-in and recovery checks for the training-only night grid option."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from car_smart_assist.config.detection import load_yolo_config, yolo_model_selection_contract
from car_smart_assist.perception.night_grid import align_night_sample, choose_shift
from car_smart_assist.perception.yolo_training import require_model_selection_contract


def example(cls=0):
    # Native band occupies rows 150..809. Grid x=4 touches the original left edge.
    row = dict(dataset="acdc", split="train", condition="night", supervised_classes=list(range(8)),
               roi_mask=None, boxes=[[cls, 6/960, (404-150)/660, 4/960, 4/660]])
    image = torch.full((3, 960, 960), 71, dtype=torch.uint8)
    image[:, 150:810] = 0
    image[:, 402:406, 4:8] = 255
    sample = dict(img=image, bboxes=torch.tensor([[6, 404, 4, 4]], dtype=torch.float32)/960,
                  cls=torch.tensor([[cls]], dtype=torch.float32))
    return sample, row


@pytest.mark.parametrize("cls", [0, 5])
def test_smallest_valid_shift_keeps_box_pixels_and_no_wrap(cls):
    sample, row = example(cls)
    image = sample["img"].clone()
    boxes = sample["bboxes"].clone()
    assert align_night_sample(sample, row, (660, 960)) == (-1, 0)
    assert torch.equal(sample["img"][:, :, :-1], image[:, :, 1:])
    assert (sample["img"][:, :, -1] == 71).all()
    assert torch.equal(sample["bboxes"][:, 2:], boxes[:, 2:])
    torch.testing.assert_close(sample["bboxes"] * 960, torch.tensor([[5., 404., 4., 4.]]),
                               rtol=0, atol=0.0001)
    assert int(sample["cls"].item()) == cls


@pytest.mark.parametrize("change", [
    dict(condition="rain"), dict(dataset="lost_and_found"), dict(split="calibration"),
    dict(split="val"), dict(split="test"),
])
def test_only_night_training_can_move(change):
    sample, row = example()
    before = sample.copy()
    assert align_night_sample(sample, {**row, **change}, (660, 960)) == (0, 0)
    assert all(sample[k] is v for k, v in before.items())


def test_non_target_and_filtered_source_edges():
    sample, row = example(1)
    assert align_night_sample(sample, row, (660, 960)) == (0, 0)
    sample, row = example()
    # Two intentionally filtered edge annotations forbid translation in either x direction.
    row["boxes"].extend([[3, .5/960, .5, 1/960, .1], [3, 959.5/960, .5, 1/960, .1]])
    assert align_night_sample(sample, row, (660, 960)) == (0, 0)
    with pytest.raises(ValueError, match="full-frame"):
        align_night_sample(sample, {**row, "roi_mask": "unsupported"}, (660, 960))


def test_never_sacrifice_other_class_or_use_non_tiny():
    # At y=404 only P3 is possible for dy=0,+/-1. The first car needs dx<0.
    # The 2px truck around x=4 would lose its only center under any nonzero x shift.
    boxes = np.array([[6, 404, 4, 4], [4, 404, 2, 2]], dtype=np.float32)/960
    bounds = np.array([[4, 402, 8, 406], [3, 403, 5, 405]])
    assert choose_shift(boxes, np.array([0, 1]), 960, bounds) == (0, 0)
    # 4 x 64 is exactly 256. No grid center is strictly inside x in (4,8).
    b = np.array([[6, 404, 4, 64]], dtype=np.float32)/960
    assert choose_shift(b, np.array([5]), 960, np.array([[4, 372, 8, 436]])) == (0, 0)


def test_contract_and_resume_identity(tmp_path):
    cfg = dict(inference=dict(imgsz=1152, iou=.5, max_det=100, confidence=.25),
               train=dict(epochs=1, seed=42, imgsz=1152, batch=4, workers=0, patience=0, deterministic=True))
    manifest = dict(joint_supervision=True, known_class_count=8, source_weights={"acdc": 1}, valid_roi_ids=[1])
    default = yolo_model_selection_contract(cfg, manifest)
    assert default == yolo_model_selection_contract(dict(cfg, night_grid_alignment=False), manifest)
    assert "night_grid_alignment" not in default["joint_selection"]
    on = yolo_model_selection_contract(dict(cfg, night_grid_alignment=True), manifest)
    assert on["joint_selection"]["night_grid_alignment"] == "v1"
    require_model_selection_contract({"model_selection_contract": on}, on)
    for before, after in ((default, on), (on, default)):
        with pytest.raises(ValueError, match="contract is missing or changed"):
            require_model_selection_contract({"model_selection_contract": before}, after)
    with pytest.raises(ValueError, match="joint supervision"):
        yolo_model_selection_contract(dict(cfg, night_grid_alignment=True), {})
    path = tmp_path / "route.yaml"
    path.write_text(yaml.safe_dump({"yolo_detection": dict(cfg, night_grid_alignment="false")}), encoding="utf8")
    with pytest.raises(ValueError, match="must be boolean"):
        load_yolo_config(path)


def test_training_factory_keeps_validation_unshifted(monkeypatch, tmp_path):
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path))
    from car_smart_assist.perception import joint_yolo_backend as backend

    manifest = dict(joint_supervision=True, known_class_count=8, source_weights={}, valid_roi_ids=[1])
    cfg = dict(inference=dict(imgsz=1152, iou=.5, max_det=100), night_grid_alignment=True)
    contract = yolo_model_selection_contract(cfg, manifest)
    factory = backend.joint_trainer(None, selection_contract=contract)
    trainer = object.__new__(factory)
    trainer.args, trainer.data = SimpleNamespace(imgsz=1152, batch=4), {}
    monkeypatch.setattr(backend, "JointDataset", lambda **kwargs: kwargs)
    assert factory.build_dataset(trainer, "train", mode="train")["night_grid_alignment"] is True
    assert factory.build_dataset(trainer, "val", mode="val")["night_grid_alignment"] is False
