"""Independent operating-point and matching oracles for tiny obstacles."""
import json

import numpy as np
import pytest
import torch

from car_smart_assist.perception.tiny_obstacle import TinyObstacleMetrics, tiny_validator
from car_smart_assist.config.detection import tiny_obstacle_settings
from car_smart_assist.perception.yolo_postprocess import calibration_identity,validate_calibration


def test_tiny_ap_ignores_matched_large_targets_and_counts_real_false_alerts():
    metric=TinyObstacleMetrics(.1)
    gt=[[0,0,4,4],[10,0,14,4],[20,0,40,20]]
    metric.add(gt,[16,16,400],[gt[2],gt[0],[50,50,54,54],gt[1]],[.99,.8,.7,.6])
    for _ in range(9):
        metric.add([],[],[],[])
    report=metric.report()
    assert report["roi_images"]==10 and report["fp_limit"]==1
    assert report["tiny_support"]==report["tiny_tp"]==2 and report["false_positives"]==1
    assert report["ap50"]==pytest.approx((51+50*2/3)/101)
    assert metric.calibration_threshold()==.6


def test_recall_grid_boundary_uses_exact_integer_counts():
    metric=TinyObstacleMetrics(0)
    boxes=[[10*i,0,10*i+4,4] for i in range(10)]
    metric.add(boxes,[16]*10,boxes[:7],[.8]*7)
    assert metric.report()["ap50"]==pytest.approx(71/101)
    assert metric.report()["recall"]==.7


def test_equal_scores_cannot_be_partially_kept_to_meet_budget():
    metric=TinyObstacleMetrics(0)
    metric.add([[0,0,4,4]],[16],[[0,0,4,4],[10,10,14,14]],[.8,.8])
    assert metric.report()["ap50"]==pytest.approx(.5)
    assert metric.calibration_threshold()==1.0
    assert metric.report()["curve_operating_point"]["tiny_tp"]==0


def test_high_score_match_stays_true_when_lower_score_duplicate_is_added():
    metric=TinyObstacleMetrics(0)
    metric.add([[0,0,4,4]],[16],[[0,0,3,4],[0,0,4,4]],[.9,.4])
    report=metric.report()
    assert report["tiny_tp"]==1 and report["false_positives"]==1
    assert report["ap50"]==1.0 and metric.calibration_threshold()==.9


def test_saturated_false_positive_can_make_calibration_infeasible():
    metric=TinyObstacleMetrics(0)
    metric.add([[0,0,4,4]],[16],[[10,10,14,14],[0,0,4,4]],[1.,.5])
    assert metric.report()["curve_operating_point"] is None
    with pytest.raises(ValueError,match="feasible"):
        metric.calibration_threshold()


def test_empty_ground_truth_has_no_fabricated_score():
    metric=TinyObstacleMetrics(.1)
    metric.add([],[],[[0,0,4,4]],[.5])
    assert metric.report()["ap50"] is None and metric.report()["tiny_support"]==0
    with pytest.raises(ValueError,match="supported"):
        metric.calibration_threshold()


def test_input_area_boundary_is_strict_and_threshold_ties_prefer_fewer_false_alerts():
    metric=TinyObstacleMetrics(2)
    metric.add([[0,0,16,16],[20,0,36,16]],[255,256],
               [[20,0,36,16],[0,0,16,16],[40,40,44,44]],[.99,.8,.2])
    assert metric.report()["tiny_support"]==1 and metric.report()["ap50"]==1
    assert metric.calibration_threshold()==.8


@pytest.mark.parametrize("areas,scores",[([-1],[.9]),([0],[.9]),([float("nan")],[.9]),([16],[float("nan")]),([16],[1.1])])
def test_invalid_metric_inputs_are_rejected(areas,scores):
    with pytest.raises(ValueError):
        TinyObstacleMetrics().add([[0,0,4,4]],areas,[[0,0,4,4]],scores)


def test_validator_counts_empty_roi_frames_and_excludes_unannotated_source():
    from types import SimpleNamespace
    class Base:
        def init_metrics(self,model):
            self.manifest={"known_class_count":8}
            self.metrics=SimpleNamespace()
        def _process_batch(self,preds,batch):
            return {"tp":None}
        def get_stats(self):
            return self.metrics.tiny_obstacle
    cls=tiny_validator(Base,{"fp_per_image":.1})
    validator=cls();validator.init_metrics(None)
    roi={"dataset":"lost_and_found","roi_mask":"mask.png"}
    empty={"cls":torch.zeros(0),"bboxes":torch.zeros(0,4),"conf":torch.zeros(0)}
    batch={"cls":torch.zeros(0),"bboxes":torch.zeros(0,4),"tiny_input_areas":torch.zeros(0),"joint_row":roi}
    validator._process_batch(empty,batch)
    pred={"cls":torch.tensor([8.]),"bboxes":torch.tensor([[0.,0.,4.,4.]]),"conf":torch.tensor([.8])}
    truth={"cls":torch.tensor([8.]),"bboxes":pred["bboxes"],"tiny_input_areas":torch.tensor([16.]),"joint_row":roi}
    validator._process_batch(pred,truth)
    validator._process_batch(pred,{**truth,"joint_row":{"dataset":"acdc","roi_mask":None}})
    result=validator.get_stats()
    assert result["roi_images"]==2 and result["tiny_support"]==1 and result["tiny_tp"]==1


def test_calibration_identity_is_symmetric_between_legacy_and_budgeted_recipe(tmp_path):
    (tmp_path/"weight.pt").write_bytes(b"independent fixture identity")
    cfg={"checkpoint":"weight.pt","inference":{"imgsz":960,"iou":.5,"max_det":100}}
    manifest={"classes":["car","road_obstacle"],"signature":"test-dataset","joint_supervision":True}
    names=["car","road_obstacle"]
    old=calibration_identity(tmp_path,cfg,names,manifest=manifest)
    cfg["tiny_obstacle"]={"architecture":"p2_p5","fp_per_image":.1}
    new=calibration_identity(tmp_path,cfg,names,manifest=manifest)
    assert "tiny_obstacle_objective" not in old and new["tiny_obstacle_objective"]["fp_per_image"]==.1
    def completed(identity):
        return {**identity,"split":"calibration","passes":["proposal_sweep","locked"],
                "confidence_threshold":.5,"class_confidence_thresholds":dict.fromkeys(names,.5),
                "class_threshold_sources":dict.fromkeys(names,"calibration")}
    for payload,identity in ((completed(old),new),(completed(new),old)):
        with pytest.raises(ValueError,match="identity"):
            validate_calibration(payload,identity,names)
    assert validate_calibration(completed(new),new,names)["confidence_threshold"]==.5


@pytest.mark.parametrize("entry",[False,{},{"architecture":"p2_p5","fp_per_image":True},
                                 {"architecture":"unknown","fp_per_image":.1},
                                 {"architecture":"p2_p5","fp_per_image":float("nan")}])
def test_invalid_tiny_settings_fail_closed(entry):
    with pytest.raises(ValueError):
        tiny_obstacle_settings({"tiny_obstacle":entry})


def test_tiny_metric_overrides_the_training_fitness():
    from car_smart_assist.perception.joint_yolo_backend import JointMetrics
    metrics=JointMetrics()
    metrics.known_count=8
    metrics.source_weights={"acdc":.5,"lost_and_found":.5}
    metrics.tiny_obstacle={"ap50":.75,"recall":.5}
    assert metrics.results_dict["fitness"]==.75
    assert metrics.results_dict["tiny_obstacle/ap50"]==.75
