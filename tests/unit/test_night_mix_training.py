"""Independent, synthetic checks for opt-in identity, collation and class gradients."""
from copy import deepcopy
import hashlib
import json

import pytest
import torch

from car_smart_assist.config.detection import yolo_model_selection_contract
from car_smart_assist.data.night_mix_training import load_night_mix, night_mix_identity
from car_smart_assist.perception.joint_yolo import JointDetectionLoss, MaskedClassificationLoss
from car_smart_assist.perception.yolo_training import require_model_selection_contract


def options(arm="external"):
    return dict(arm=arm, receipt="v2/accepted.json", receipt_sha256="a"*64, intake="in/accepted.json")


def test_legacy_contract_unchanged_and_switch_requires_new_run():
    cfg = dict(inference=dict(imgsz=1152, iou=.5, max_det=100))
    db = dict(joint_supervision=True, known_class_count=8, source_weights={}, valid_roi_ids=[1])
    base = yolo_model_selection_contract(cfg, db)
    assert base["joint_selection"] == dict(known_class_count=8, source_weights={},
                                            valid_roi_ids=[1], foreground_exclusive=True)
    extra = yolo_model_selection_contract(dict(cfg, night_mix_v2=options()), db)
    assert extra["joint_selection"]["night_mix_v2"] == dict(
        adapter=1, arm="external", receipt_sha256="a"*64, extra_obstacle_supervision=False)
    for target in (base, yolo_model_selection_contract(dict(cfg, night_mix_v2=options("replay")), db),
                   yolo_model_selection_contract(
                       dict(cfg, night_mix_v2=dict(options(), receipt_sha256="b"*64)), db)):
        with pytest.raises(ValueError, match="contract"):
            require_model_selection_contract({"model_selection_contract": extra}, target)
    require_model_selection_contract({"model_selection_contract": extra}, deepcopy(extra))


@pytest.mark.parametrize("bad", [None, {}, options("other"), dict(options(), intake=""),
                                 dict(options(), receipt_sha256="xx"), dict(options(), extra_key=True)])
def test_reject_partial_mix(bad):
    with pytest.raises(ValueError, match="night_mix_v2"):
        night_mix_identity(dict(night_mix_v2=bad))


def test_no_single_source_or_shifted_mix():
    cfg = dict(night_mix_v2=options(), inference=dict(imgsz=1152, iou=.5, max_det=100))
    with pytest.raises(ValueError, match="joint"):
        yolo_model_selection_contract(cfg, {})
    for change in (dict(night_grid_alignment=True), dict(train={"rect": True})):
        with pytest.raises(ValueError, match="grid"):
            night_mix_identity(dict(cfg, **change))


class ToyLoss:
    """Three positions in a single row, with manual targets at positions 0 and 2."""

    def __init__(self, exclusive):
        self.bce = MaskedClassificationLoss(exclusive)

    def __call__(self, predictions, batch):
        return self.bce(predictions[0].squeeze(2).transpose(1, 2), batch["targets"])


def toy_inputs(exclusive=True):
    task = object.__new__(JointDetectionLoss)
    task.obstacle_class, task.require_mix = 8, True
    task.base = ToyLoss(exclusive)
    logits = torch.zeros((4, 9, 1, 3), requires_grad=True)
    targets = torch.zeros((4, 3, 9))
    targets[0, 0, 0] = 1
    targets[1, 0, 5] = .75
    targets[2, 2, 8] = 1
    # Frame 0 original ACDC, 1 extra, 2 obstacle, 3 extra with no labels.
    batch = dict(targets=targets, night_mix_extra=torch.tensor([False, True, False, True]),
                 source_loss_weight=torch.tensor([1., 1., 4., 1.]),
                 class_supervision=torch.tensor([[True]*8 + [False], [True]*8 + [False],
                                                 [False]*8 + [True], [True]*8 + [False]]),
                 obstacle_roi=torch.tensor([[[1, 1, 1]], [[1, 1, 1]], [[1, 0, 0]], [[1, 1, 1]]]))
    return task, logits, batch


@pytest.mark.parametrize("exclusive", [True, False])
def test_direct_gradients_preserve_native_roi_and_mask_all_extra_positions(exclusive):
    task, logits, batch = toy_inputs(exclusive)
    loss = task([logits], batch)
    grad, = torch.autograd.grad(loss.sum(), logits)
    # At zero logits the derivative is weight * (0.5 - target).
    assert torch.equal(grad[0, 8, 0], torch.tensor([.5 if exclusive else 0., 0., 0.]))
    assert torch.equal(grad[2, 8, 0], torch.tensor([2., 0., -2.]))
    assert grad[1, 5, 0, 0] == -.25 and grad[1, 0, 0, 0] == .5
    assert grad[2, 5, 0, 2] == (2. if exclusive else 0.)
    assert (grad[3, :8] == .5).all()
    assert torch.count_nonzero(loss[[1, 3], :, 8]) == 0
    assert torch.count_nonzero(grad[[1, 3], 8]) == 0
    assert task.base.bce.blocked is task.base.bce.valid is task.base.bce.weights is None
    original = {k: v for k, v in batch.items() if k != "night_mix_extra"}
    with pytest.raises(ValueError, match="markers"):
        task([logits], original)
    with torch.no_grad():  # validation uses the original policy, even with the mix trainer.
        val = task([logits], original)
        assert (val[1, 0, 8] > 0).item() == exclusive


def test_malformed_marker_and_error_path_do_not_leak_state():
    task, logits, batch = toy_inputs()
    for bad in (torch.ones(4), torch.ones(1, dtype=torch.bool)):
        with pytest.raises(ValueError, match="marker"):
            task([logits], dict(batch, night_mix_extra=bad))
    batch.pop("targets")
    with pytest.raises(KeyError, match="targets"):
        task([logits], batch)
    assert task.base.bce.blocked is task.base.bce.valid is task.base.bce.weights is None


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj).encode()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def local(root, bad=""):
    # Check receipts and native coordinate conversion without decoding a synthetic image.
    classes = "car truck bus motorcycle bicycle person rider train road_obstacle".split()
    a = root / "base/images/train/acdc/night/replay.png"
    b = root / "data/external/bdd100k/images/100k/train/aa-key.jpg"
    native_sha, new_sha = put(a, "local"), put(b, "external")
    base = dict(image=a.relative_to(root / "base").as_posix(), sha256=native_sha, dataset="acdc",
                split="train", condition="night", supervised_classes=list(range(8)), roi_mask=None,
                boxes=[[5, .5, .5, .25, .5]])
    db = dict(images=[base], known_class_count=8, joint_supervision=True,
              classes=[dict(name=n) for n in classes])
    proj = put(root / "base/manifest.json", db)
    row = dict(image="images/100k/train/aa-key.jpg", clip_id="aa-key", sha256=new_sha, rgb_sha256="rgb",
               timeofday="night", targets=[dict(box=[160, 90, 480, 450], class_id=5)])
    hold = dict(row, image="images/100k/val/bb-key.jpg", clip_id="bb-key", rgb_sha256="val", sha256="other")
    if bad in ("sha256", "rgb_sha256", "clip_id"):
        hold[bad] = row[bad]
    if bad == "val":
        row["image"] = "images/100k/val/aa-key.jpg"
    if bad == "obstacle":
        row["targets"][0]["class_id"] = 8
    if bad == "missing":
        row["targets"] = []
    pools = dict(candidate_only=dict(source_split="train", frames=[row]),
                 external_holdout=dict(source_split="val", frames=[hold]))
    ix = put(root / "in/index.json", dict(pools=pools, dataset="bdd100k/det_20", schema_version=1,
             classes=classes, deployment=False, supervised_classes=list(range(8)),
             scored_classes=[0, 5], project_manifest_sha256=proj))
    intake = put(root / "in/accepted.json", dict(deployment=False, restricted_research_copy=True,
                                                checksums={"index.json": ix}))
    goal = [0]*5 + [1] + [0]*6
    original = [1, 0, 0, 0, 1, 1, 0, 0]
    plan = dict(schema="night_mix_v2", purpose="local_noncommercial_research", deployment=False,
                baseline_plan_sha256="a", baseline_receipt_sha256="b",
                extra_allow_obstacle_negative=bad == "negative", extra_supervised_classes=list(range(8)),
                extra_exposure=original, replay_counts=goal, v2_counts=goal, receipt_sha256=intake,
                base_train_size=1, samples_per_arm=2, project_manifest_sha256=proj, index_sha256=ix,
                extra_acdc_replay=[dict(image=base["image"], sha256=native_sha)],
                extra_bdd_train=[dict(image=row["image"], sha256=new_sha, clip_id="aa-key")])
    p = put(root / "v2/plan.json", plan)
    c = put(root / "v2/comparison.json", dict(replay=goal, second=goal, original_quotas=original))
    verified = put(root / "v2/accepted.json", dict(publication=False,
                   baseline_plan_sha256="a", baseline_receipt_sha256="b",
                   checksums={"plan.json": p, "comparison.json": c}))
    return dict(data="base/data.yaml", night_mix_v2=dict(options(), receipt_sha256=verified)), db


def test_two_arms_have_distinct_identity_and_no_second_endpoint_expansion(tmp_path):
    cfg, db = local(tmp_path)
    ext = load_night_mix(tmp_path, cfg, db)
    assert ext.frames[0].boxes == ((5, .25, .375, .25, .5),)
    cfg["night_mix_v2"]["arm"] = "replay"
    replay = load_night_mix(tmp_path, cfg, db)
    assert replay.frames[0].boxes is None and replay.frames[0].path.name == "replay.png"
    assert replay.identity != ext.identity


@pytest.mark.parametrize("issue", ["sha256", "rgb_sha256", "clip_id", "val", "obstacle", "negative", "missing"])
def test_no_cross_split_unknown_supervision_or_dropped_labels(tmp_path, issue):
    cfg, db = local(tmp_path, issue)
    with pytest.raises(ValueError):
        load_night_mix(tmp_path, cfg, db)


@pytest.mark.parametrize("path", ["v2/accepted.json", "v2/plan.json", "v2/comparison.json",
                                 "in/index.json", "base/manifest.json",
                                 "data/external/bdd100k/images/100k/train/aa-key.jpg"])
def test_input_hashes_bound_before_training(tmp_path, path):
    cfg, db = local(tmp_path)
    (tmp_path / path).write_bytes(b"changed")
    with pytest.raises(ValueError):
        load_night_mix(tmp_path, cfg, db)


def test_same_path_replay_marker_and_batch_indices_are_sample_local(monkeypatch, tmp_path):
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "settings"))
    from car_smart_assist.perception.joint_yolo_backend import NightMixDataset

    def sample(extra, classes):
        return dict(img=torch.zeros(3, 8, 8), im_file="shared.png", night_mix_extra=extra,
                    class_supervision=torch.arange(9) < 8, obstacle_roi=torch.ones(8, 8),
                    source_loss_weight=torch.tensor(1.), cls=torch.tensor(classes).float().reshape(-1, 1),
                    batch_idx=torch.zeros(len(classes)), bboxes=torch.ones(len(classes), 4))
    base, replay, empty = sample(False, [0, 5]), sample(True, [0, 5]), sample(True, [])
    for _ in range(2):
        batch = NightMixDataset.collate_fn([base, replay, empty])
        assert batch["night_mix_extra"].tolist() == [False, True, True]
        assert batch["batch_idx"].tolist() == [0, 0, 1, 1]
        assert not replay["batch_idx"].any()
    with pytest.raises(ValueError, match="traffic"):
        NightMixDataset.collate_fn([sample(True, [8])])
    with pytest.raises(ValueError, match="marker"):
        NightMixDataset.collate_fn([sample(None, [5])])


def test_factory_binds_arm_and_never_appends_to_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "settings"))
    from types import SimpleNamespace
    from car_smart_assist.perception import joint_yolo_backend as backend

    key = night_mix_identity(dict(night_mix_v2=options()))
    contract = dict(joint_selection=dict(night_mix_v2=key))
    with pytest.raises(ValueError, match="disagree"):
        backend.joint_trainer(None, selection_contract=contract)
    mix = SimpleNamespace(identity=key)
    factory = backend.joint_trainer(None, selection_contract=contract, night_mix=mix)
    trainer = object.__new__(factory)
    trainer.args, trainer.data = SimpleNamespace(imgsz=1152, batch=4), {}
    trainer.validation_args = lambda: trainer.args
    monkeypatch.setattr(backend, "NightMixDataset", lambda **kw: ("extra", kw))
    monkeypatch.setattr(backend, "JointDataset", lambda **kw: ("base", kw))
    mode, train = trainer.build_dataset("train")
    assert mode == "extra" and train["night_mix"] is mix and train["augment"]
    mode, val = trainer.build_dataset("val", mode="val")
    assert mode == "base" and "night_mix" not in val and not val["augment"]
