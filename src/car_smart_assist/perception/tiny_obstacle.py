"""Size-focused obstacle metrics on declared obstacle ROI frames."""
from decimal import Decimal, ROUND_FLOOR
import math

import numpy as np

from car_smart_assist.perception.detection_diagnostics import _boxes, _iou


class TinyObstacleMetrics:
    """Confidence-first IoU50 matching with whole-score-group operating points."""
    def __init__(self, fp_per_image=.1):
        if isinstance(fp_per_image, bool) or not math.isfinite(fp_per_image) or fp_per_image < 0:
            raise ValueError("Obstacle false-positive budget must be finite and nonnegative")
        self.budget = float(fp_per_image)
        self.frames = 0
        self.support = 0
        self.predictions = []

    def add(self, gt_boxes, input_areas, pred_boxes, scores):
        areas = np.asarray(input_areas, dtype=np.float64)
        scores = np.asarray(scores, dtype=np.float64)
        if areas.ndim != 1 or not np.isfinite(areas).all() or (areas <= 0).any():
            raise ValueError("Invalid obstacle input areas")
        if scores.ndim != 1 or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("Invalid obstacle scores")
        targets, boxes = _boxes(gt_boxes,len(areas)), _boxes(pred_boxes,len(scores))
        overlap = _iou(targets,boxes)
        used = set()
        self.frames += 1
        self.support += int((areas < 256).sum())
        for i in np.argsort(-scores, kind="stable"):
            candidates = [g for g in range(len(areas)) if g not in used and overlap[g,i] >= .5]
            match = max(candidates,key=lambda g:(overlap[g,i],-g)) if candidates else None
            if match is not None:
                used.add(match)
            self.predictions.append((float(scores[i]),match is not None and areas[match] < 256,match is None))

    def report(self):
        records = np.asarray(sorted(self.predictions,key=lambda x:-x[0]),dtype=np.float64).reshape(-1,3)
        fp_limit = int((Decimal(str(self.budget))*self.frames).to_integral_value(rounding=ROUND_FLOOR))
        # A threshold of 1 is the empty operating point unless a score is exactly 1.
        empty_allowed = not len(records) or records[0,0] < 1
        best = {"threshold":1.0,"tiny_tp":0,"fp":0} if empty_allowed else None
        if len(records):
            tp = np.cumsum(records[:,1])
            fp = np.cumsum(records[:,2])
            ends = np.flatnonzero(np.r_[records[:-1,0] != records[1:,0],True])
            precision = np.divide(tp[ends],tp[ends]+fp[ends],out=np.zeros(len(ends)),where=(tp[ends]+fp[ends])>0)
            for i in ends:
                if fp[i] <= fp_limit:
                    item={"threshold":float(records[i,0]),"tiny_tp":int(tp[i]),"fp":int(fp[i])}
                    if item["threshold"] > 0 and (best is None or (item["tiny_tp"],-item["fp"],item["threshold"]) >
                                                         (best["tiny_tp"],-best["fp"],best["threshold"])):
                        best=item
            ap = float(np.mean([precision[tp[ends]*100 >= q*self.support].max(initial=0) for q in range(101)]))
            total_tp,total_fp=int(tp[-1]),int(fp[-1])
        else:
            ap,total_tp,total_fp=0.0,0,0
        return {"version":1,"roi_images":self.frames,"tiny_support":self.support,
                "tiny_tp":total_tp,"false_positives":total_fp,
                "recall":total_tp/self.support if self.support else None,
                "fp_per_roi_image":total_fp/self.frames if self.frames else None,
                "ap50":ap if self.support else None,"budget_fp_per_image":self.budget,"fp_limit":fp_limit,
                "curve_operating_point":best,
                "matching":"confidence descending, stable prediction ties, best unused IoU>=0.5; larger matched GT ignored in tiny AP",
                "size":"input area <256; obstacle ROI supervision only"}

    def calibration_threshold(self):
        return calibration_threshold(self.report())


def calibration_threshold(report):
    point=report["curve_operating_point"]
    if report["tiny_support"]==0 or report["roi_images"]==0 or point is None:
        raise ValueError("No supported feasible tiny-obstacle calibration operating point")
    return point["threshold"]


def tiny_validator(base, settings):
    """Collect every declared ROI frame, including no-GT/no-prediction frames."""
    class Validator(base):
        def init_metrics(self, model):
            result=super().init_metrics(model)
            self.tiny_collector=TinyObstacleMetrics(settings["fp_per_image"])
            return result

        def _prepare_batch(self, si, batch):
            result=super()._prepare_batch(si,batch)
            boxes=batch["bboxes"][batch["batch_idx"]==si]
            h,w=batch["img"].shape[-2:]
            result["tiny_input_areas"]=boxes[:,2]*w*boxes[:,3]*h
            return result

        def _process_batch(self, preds, batch):
            result=super()._process_batch(preds,batch)
            row=batch["joint_row"]
            if row["dataset"]=="lost_and_found" and row["roi_mask"]:
                obstacle=self.manifest["known_class_count"]
                gt=batch["cls"].reshape(-1)==obstacle
                pred=preds["cls"].reshape(-1)==obstacle
                def cpu(x):
                    return x.detach().cpu().numpy()
                self.tiny_collector.add(cpu(batch["bboxes"][gt]),cpu(batch["tiny_input_areas"][gt]),
                                        cpu(preds["bboxes"][pred]),cpu(preds["conf"][pred]))
            return result

        def get_stats(self):
            report=self.tiny_collector.report()
            if report["tiny_support"]==0:
                raise ValueError("Tiny-obstacle objective requires positive ROI validation support")
            self.metrics.tiny_obstacle=report
            return super().get_stats()

    return Validator
