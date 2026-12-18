"""Hand-counted anchors and isolated regressions for the opt-in night batch order."""
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import RandomSampler

from car_smart_assist.config.detection import yolo_model_selection_contract
from car_smart_assist.data.night_batching import (
    BatchProfiles, PairedNightSampler, batch_profiles, matched_order,
)
from car_smart_assist.data.night_mix_training import night_mix_identity
from car_smart_assist.perception.yolo_training import require_model_selection_contract


def item(cls, area):
    return dict(class_id=cls, box=[0, 0, 16, area / 9])


def profiles(rows, size=2):
    native = [dict(boxes=[[c, .5, .5, 1/960, a/540] for c, a in row]) for row in rows]
    external = [dict(targets=[item(c, a) for c, a in row]) for row in reversed(rows)]
    return batch_profiles(native, external, size)


def test_area_boundaries_and_traffic_channels():
    p = profiles([[(c, a) for c in range(8) for a in (63, 64, 255, 256)]])
    expected = (32,) + (4,)*8 + (1, 2, 1)*8
    assert p.replay == p.external == (expected,)
    with pytest.raises(ValueError, match="traffic"):
        profiles([[(8, 100)]])
    with pytest.raises(ValueError, match="quotas"):
        batch_profiles([{"boxes": []}], [{"targets": [item(0, 20)]}], 4)


@pytest.mark.parametrize("rows", [
    [[(0, 100), (0, 100)], []],
    [[(0, 100)], [(5, 100)]],
    [[(5, 63)], [(5, 64)]],
    [[(6, 255)], [(6, 256)]],
])
def test_assignment_recovers_exact_match_by_count_class_or_size(rows):
    pair = profiles(rows)
    # Native order A/B, external B/A. Only the final two logical slots may trade places.
    assert matched_order([0, 3, 4, 1, 2], [3, 0, 1], pair) == [0, 4, 3, 1, 2]


def test_aggregate_match_keeps_compensating_slots():
    # Slot-level costs favour swaps but batch totals are already identical.
    base = [2, 1]
    p = BatchProfiles(3, ((0,), (4,), (1,), (3,)), ((1,), (3,), (0,), (4,)))
    order = [0, 2, 3, 4, 1, 5]
    assert matched_order(order, base, p) == order


def test_cross_batch_exchange_improves_an_individual_slot_tie():
    # Target sums are 4 and 6. Individual matches for target 2 are tied.
    # Donors have counts 1, 1, 3, 5. A perfect aggregate assignment exists: 1+3 and 1+5.
    p = BatchProfiles(3, ((2,), (2,), (2,), (4,)), ((1,), (1,), (3,), (5,)))
    order = [0, 2, 3, 1, 4, 5]
    result = matched_order(order, [1, 1], p)
    assert result[::3] == [0, 1] and sorted(result) == list(range(6))
    assert [sum(p.external[i-2][0] for i in result[k:k+2]) for k in (1, 4)] == [4, 6]


@pytest.mark.parametrize("bad", [[0, 1, 2, 2], [0, 1, 2], [0, 1, -1, 3], [0, 1, 2, 4]])
def test_incomplete_or_repeated_draw_refused(bad):
    with pytest.raises(ValueError, match="permutation"):
        matched_order(bad, [0, 0], profiles([[], []]))


class Slots:
    def __init__(self, base, total):
        self.night_mix = SimpleNamespace(base_size=base)
        self.labels = [{"cls": list(range(i % 4))} for i in range(total)]

    def __len__(self):
        return len(self.labels)


def test_real_dimensions_and_rng_draws_across_epochs():
    ds = Slots(1914, 2058)
    items = [([(i % 8, 28 + (i % 12)*32)] * (i % 5)) for i in range(144)]
    spec = profiles(items, 4)
    a = torch.Generator().manual_seed(42)
    b = torch.Generator().manual_seed(42)
    vanilla = RandomSampler(ds, generator=a)
    paired = PairedNightSampler(ds, spec, b)
    previous = None
    for _ in range(3):
        orig = list(vanilla)
        new = list(paired)
        assert sorted(new) == list(range(2058))
        assert all((x == y if x < 1914 else y >= 1914) for x, y in zip(orig, new, strict=True))
        assert [sum(i >= 1914 for i in new[j:j+4]) for j in range(0, 2058, 4)] == [
            sum(i >= 1914 for i in orig[j:j+4]) for j in range(0, 2058, 4)]
        assert new != previous and torch.equal(a.get_state(), b.get_state())
        previous = new


def test_resume_and_invalid_combinations():
    opts = dict(arm="external", receipt="verified.json", receipt_sha256="a"*64, intake="intake.json")
    cfg = dict(train={"batch": 4}, inference={"imgsz": 1152, "iou": .5, "max_det": 100})
    manifest = dict(joint_supervision=True, known_class_count=8, source_weights={}, valid_roi_ids=[1])
    old = yolo_model_selection_contract(dict(cfg, night_mix_v2=opts), manifest)
    assert "batching" not in old["joint_selection"]["night_mix_v2"]
    paired = dict(opts, batching="paired_v1")
    now = yolo_model_selection_contract(dict(cfg, night_mix_v2=paired), manifest)
    assert now["joint_selection"]["night_mix_v2"]["batching"] == {"mode": "paired_v1", "batch_size": 4}
    changed = yolo_model_selection_contract(dict(cfg, night_mix_v2=paired, train={"batch": 8}), manifest)
    for other in (old, changed):
        with pytest.raises(ValueError, match="contract"):
            require_model_selection_contract({"model_selection_contract": now}, other)
    for bad in (dict(paired, batching="future"), dict(paired, arm="replay"), dict(paired, typo=True)):
        with pytest.raises(ValueError):
            night_mix_identity(dict(cfg, night_mix_v2=bad))
    for size in (None, True, -1, 0):
        with pytest.raises(ValueError):
            night_mix_identity(dict(train={"batch": size}, night_mix_v2=paired))


def test_dataloader_regression_and_unsupported_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "settings"))
    from ultralytics.models.yolo.detect import DetectionTrainer
    from car_smart_assist.perception.joint_yolo_backend import joint_trainer

    def sentinel(self, dataset_path, batch_size=16, rank=0, mode="train"):
        return (dataset_path, batch_size, rank, mode)

    monkeypatch.setattr(DetectionTrainer, "get_dataloader", sentinel)
    factory = joint_trainer(None, selection_contract={"joint_selection": {}})
    default = object.__new__(factory)
    assert default.get_dataloader("a", 4, -1) == ("a", 4, -1, "train")
    mix = SimpleNamespace(identity={"arm": "external"}, pairing=profiles([[], []], 4))
    cls = joint_trainer(None, selection_contract={"joint_selection": {"night_mix_v2": mix.identity}},
                        night_mix=mix)
    trainer = object.__new__(cls)
    assert trainer.get_dataloader("b", 4, -1, "val") == ("b", 4, -1, "val")
    with pytest.raises(ValueError, match="single-process"):
        trainer.get_dataloader("a", 4, 0)
    with pytest.raises(ValueError, match="batch size"):
        trainer.get_dataloader("a", 8, -1)
