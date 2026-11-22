"""Independent numeric oracles for obstacle-only VFL and experiment identities."""
from copy import deepcopy
import math
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from car_smart_assist.config.detection import (
    normalize_classification_loss, validate_classification_checkpoint, yolo_model_selection_contract,
)
from car_smart_assist.perception.joint_yolo import MaskedClassificationLoss, JointDetectionLoss
from car_smart_assist.perception.yolo_postprocess import calibration_identity, validate_calibration
from car_smart_assist.perception.yolo_training import require_model_selection_contract

VFL={"mode":"obstacle_vfl","alpha":.75,"gamma":2.0}


def loss_for(valid, weights, recipe=None, exclusive=True):
    loss=MaskedClassificationLoss(exclusive,classification_loss=recipe,obstacle_class=8)
    loss.valid=valid;loss.weights=weights
    return loss


def test_hand_values_and_full_gradients_only_change_the_ninth_column():
    logits=torch.zeros(1,3,9,dtype=torch.float64,requires_grad=True)
    targets=torch.zeros_like(logits)
    targets[0,:,8]=torch.tensor([1.,.5,0.])
    targets[0,0,0]=1.
    loss=loss_for(torch.ones_like(targets,dtype=torch.bool),torch.full((1,1,1),2.),VFL)
    actual=loss(logits,targets)
    expected=torch.full_like(logits,2*math.log(2))
    expected[0,:,8]=torch.tensor([2*math.log(2),math.log(2),3*math.log(2)/8],dtype=torch.float64)
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    actual.sum().backward()
    gradient=torch.ones_like(logits)
    gradient[0,0,0]=-1
    gradient[0,:,8]=torch.tensor([-1.,0.,3*math.log(2)/8+3/16],dtype=torch.float64)
    torch.testing.assert_close(logits.grad,gradient,rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize("exclusive",[False,True])
def test_roi_and_unannotated_background_mask_remains_effective(exclusive):
    x=torch.zeros(2,3,9,requires_grad=True)
    y=torch.zeros_like(x)
    y[0,2,0]=1.;y[1,2,8]=1.
    valid=torch.zeros_like(x,dtype=torch.bool)
    valid[0,:,:8]=True
    valid[1,0,8]=True
    loss=loss_for(valid,torch.ones(2,1,1),VFL,exclusive)
    out=loss(x,y);out.sum().backward()
    assert x.grad[0,0,8]==0 and x.grad[1,1].count_nonzero()==0
    assert x.grad[1,0,:8].count_nonzero()==0 and x.grad[1,0,8]>0
    assert x.grad[1,2,8]<0
    assert bool(x.grad[0,2,8]>0)==exclusive
    assert bool((x.grad[1,2,:8]>0).all())==exclusive


def test_default_explicit_and_old_serialized_bce_keep_the_legacy_arithmetic():
    x=torch.tensor([[[.2,-.3,.7,.9,-1.,2.,.4,-.9,.5]]],requires_grad=True)
    y=torch.tensor([[[0.,0.,.2,0.,0.,0.,0.,0.,.7]]])
    valid=torch.ones_like(x,dtype=torch.bool)
    expected=F.binary_cross_entropy_with_logits(x,y,reduction="none")*valid*2
    for recipe,legacy in ((None,False),({"mode":"bce"},False),(None,True)):
        loss=loss_for(valid,torch.full((1,1,1),2.),recipe)
        if legacy:del loss.classification_loss
        actual=loss(x,y)
        assert torch.equal(actual,expected)
        assert torch.equal(torch.autograd.grad(actual.sum(),x,retain_graph=True)[0],
                           torch.autograd.grad(expected.sum(),x,retain_graph=True)[0])


@pytest.mark.parametrize("value",[False,[],{"mode":"vfl"},{"mode":"bad"},{"mode":"obstacle_vfl","alpha":True},
    {"mode":"obstacle_vfl","gamma":-1},{"mode":"obstacle_vfl","alpha":float("nan")},
    {"mode":"obstacle_vfl","gamma":float("inf")},{"mode":"bce","gamma":2},{"mode":"bce","extra":1}])
def test_invalid_classification_recipes_rejected(value):
    with pytest.raises(ValueError):normalize_classification_loss(value)


def test_recipe_and_shape_guards_do_not_silently_fall_back():
    assert normalize_classification_loss()=={"mode":"bce"}
    assert normalize_classification_loss({"mode":"obstacle_vfl"})==VFL
    for recipe in ({},False):
        with pytest.raises(ValueError):JointDetectionLoss(None,8,classification_loss=recipe)
    with pytest.raises(ValueError,match="obstacle_class"):
        JointDetectionLoss(None,7,classification_loss=VFL)
    loss=loss_for(torch.ones(1,1,8,dtype=torch.bool),torch.ones(1,1,1),VFL)
    with pytest.raises(ValueError,match="nine"):
        loss(torch.zeros(1,1,8),torch.zeros(1,1,8))


def fixture_contract():
    cfg={"inference":{"imgsz":960,"iou":.5,"max_det":100},"tiny_obstacle":{"fp_per_image":.1}}
    names=["car","truck","bus","motorcycle","bicycle","person","rider","train","road_obstacle"]
    manifest={"joint_supervision":True,"known_class_count":8,"classes":[{"name":n} for n in names],
              "source_weights":{"acdc":.5,"lost_and_found":.5},"valid_roi_ids":[1,2],"signature":"fixture"}
    return cfg,manifest,names


def test_training_recipe_and_objective_are_bound_for_resume():
    cfg,manifest,_=fixture_contract()
    baseline=yolo_model_selection_contract(cfg,manifest)
    candidate=yolo_model_selection_contract({**cfg,"classification_loss":VFL},manifest)
    assert baseline["fitness"]==candidate["fitness"]=="tiny_obstacle/ap50"
    assert "training_classification_loss" not in baseline
    assert candidate["training_classification_loss"]==VFL
    require_model_selection_contract({"model_selection_contract":candidate},candidate)
    for other in (baseline,yolo_model_selection_contract({**cfg,"classification_loss":{**VFL,"gamma":1}},manifest),
                  yolo_model_selection_contract({**cfg,"classification_loss":VFL,
                                                 "tiny_obstacle":{"fp_per_image":.2}},manifest)):
        with pytest.raises(ValueError):
            require_model_selection_contract({"model_selection_contract":candidate},other)
        with pytest.raises(ValueError):
            require_model_selection_contract({"model_selection_contract":other},candidate)
    with pytest.raises(ValueError,match="joint"):
        yolo_model_selection_contract({**cfg,"classification_loss":VFL},{**manifest,"joint_supervision":False})
    broken=deepcopy(manifest);broken["classes"][8]["name"]="unrelated"
    with pytest.raises(ValueError,match="index 8"):
        yolo_model_selection_contract({**cfg,"classification_loss":VFL},broken)


def test_default_selection_contract_preserves_legacy_identity():
    cfg,manifest,_=fixture_contract()
    del cfg["tiny_obstacle"]
    expected={"schema_version":1,"postprocess_version":"best_class_threshold_v1",
              "ap_mode":"ap_sweep","sweep_confidence":.001,"imgsz":960,"nms_iou":.5,
              "max_det":100,"max_nms":30000,"max_wh":7680,"agnostic_nms":False,
              "class_selection":"original_best_class_only","threshold_comparison":">=",
              "task":"detect","fitness":"0.1*mAP50+0.9*mAP50_95",
              "joint_selection":{"known_class_count":8,"source_weights":{"acdc":.5,"lost_and_found":.5},
                                 "valid_roi_ids":[1,2],"foreground_exclusive":True}}
    assert yolo_model_selection_contract(cfg,manifest)==expected
    assert yolo_model_selection_contract({**cfg,"classification_loss":{"mode":"bce"}},manifest)==expected


def test_calibration_rejects_recipe_and_budget_cross_use_symmetrically(tmp_path):
    cfg,manifest,names=fixture_contract()
    cfg["checkpoint"]="weight.pt";(tmp_path/"weight.pt").write_bytes(b"independent fixture")
    baseline=calibration_identity(tmp_path,cfg,names,manifest=manifest)
    candidate=calibration_identity(tmp_path,{**cfg,"classification_loss":VFL},names,manifest=manifest)
    def payload(identity):
        return {**identity,"split":"calibration","passes":["proposal_sweep","locked"],
                "confidence_threshold":.5,"class_confidence_thresholds":dict.fromkeys(names,.5),
                "class_threshold_sources":dict.fromkeys(names,"fixture")}
    validate_calibration(payload(candidate),candidate,names)
    for a,b in ((baseline,candidate),(candidate,baseline)):
        with pytest.raises(ValueError,match="identity"):validate_calibration(payload(a),b,names)
    validate_classification_checkpoint(SimpleNamespace(),cfg)
    validate_classification_checkpoint(SimpleNamespace(joint_classification_loss=VFL),
                                       {**cfg,"classification_loss":VFL})
    with pytest.raises(ValueError,match="recipe"):
        validate_classification_checkpoint(SimpleNamespace(joint_classification_loss=VFL),cfg)
    with pytest.raises(ValueError,match="recipe"):
        validate_classification_checkpoint(SimpleNamespace(),{**cfg,"classification_loss":VFL})


def test_training_counter_records_real_optimizer_steps_and_order(monkeypatch):
    import hashlib,json
    from car_smart_assist.perception import joint_yolo_backend as backend
    class Base:
        def preprocess_batch(self,batch):return batch
    monkeypatch.setattr(backend,"detection_trainer_for_resume",lambda *a,**k:Base)
    cfg,manifest,_=fixture_contract()
    cls=backend.joint_trainer(None,selection_contract=yolo_model_selection_contract(cfg,manifest))
    trainer=cls()
    value=torch.nn.Parameter(torch.tensor(1.))
    trainer.optimizer=torch.optim.SGD([value],lr=.1)
    for paths in (["one","two"],["three"]):
        trainer.preprocess_batch({"im_file":paths})
    value.grad=torch.tensor(1.);trainer.optimizer.step()
    receipt=trainer.experiment_receipt()
    assert receipt["images"]==3 and receipt["batches"]==2 and receipt["optimizer_updates"]==1
    expected=hashlib.sha256((json.dumps(["one","two"])+"\n"+json.dumps(["three"])+"\n").encode()).hexdigest()
    assert receipt["order_sha256"]==expected
