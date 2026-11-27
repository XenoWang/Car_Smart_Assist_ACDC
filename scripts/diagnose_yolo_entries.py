"""Frozen YOLO entry-point comparison for PRD 8.30. No training or threshold fitting."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from car_smart_assist.config.detection import YOLO_LOCKED_MODE, load_yolo_config
from car_smart_assist.data.image_input import to_rgb_uint8
from car_smart_assist.data.joint_paths import detection_data_scope
from car_smart_assist.perception.detection_candidate_trace import (
    candidate_steps, compare_target, match_targets, score_eligible, target_evidence,
)
from car_smart_assist.perception.detection_yolo import YoloDetectionPredictor
from car_smart_assist.perception.yolo_postprocess import calibration_path, ordered_class_names

BASE = ROOT / "artifacts/reports/yolo_entry_attribution_20261127"
CONFIG = ROOT / "configs/model/yolo_detection.yaml"
VAL_ARCHIVE = ROOT / "artifacts/reports/yolo_baseline_20261105/attempt-1j0myjus/quality/best_class_threshold_v1/val_diagnostics.json"
ADAPTER_ARCHIVE = ROOT / "artifacts/reports/yolo_io_optimization_20261105/attempt-cmed4rrr/equivalence_optimized/predictions.json"
TEN = {
    ("000000_000110", 0), ("000000_000130", 0), ("000000_000160", 0),
    ("000001_000100", 1), ("000001_000110", 1), ("000001_000140", 1),
    ("000002_000110", 0), ("000002_000120", 0), ("000003_000100", 0), ("000003_000130", 0),
}
ROUTES = ("validator_batch", "validator_single", "validator_common", "adapter")


def checked_file(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Input identity changed: {path}")


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def as_array(tensor):
    return tensor.detach().cpu().numpy()


def checksum(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def raw_tensor(pred):
    return pred[0] if isinstance(pred, (tuple, list)) else pred


def detection_tensor(result):
    return torch.cat([result["bboxes"], result["conf"][:, None], result["cls"][:, None]], dim=1)


def geometry_for_adapter(rgb, canvas, size):
    height, width = rgb.shape[:2]
    gain = size / max(height, width)
    new_w, new_h = round(width * gain), round(height * gain)
    return [new_w / width, new_h / height, round((canvas[1] - new_w) / 2 - 0.1),
            round((canvas[0] - new_h) / 2 - 0.1)]


def verify_pixels(rgb, tensor, geometry):
    gx, gy, left, top = geometry
    h, w = rgb.shape[:2]
    resized = cv2.resize(rgb, (round(w * gx), round(h * gy)), interpolation=cv2.INTER_LINEAR)
    ch, cw = tensor.shape[-2:]
    dh, dw = ch - resized.shape[0], cw - resized.shape[1]
    if dh < top or dw < left or min(left, top) < 0:
        return False
    restored = cv2.copyMakeBorder(resized, top, dh - top, left, dw - left, cv2.BORDER_CONSTANT,
                                  value=(114, 114, 114))
    pixels = tensor[0].mul(255).round().byte().permute(1, 2, 0)
    return np.array_equal(restored, as_array(pixels))


def archived_hits(frame, archived_result, names, row, roi):
    targets = frame["targets"]
    vp = np.array([[*p["box"], p["score"], p["class_id"]] for p in frame["predictions"]]).reshape(-1, 6)
    ap = np.array([[*p["bbox"], p["confidence"], names.index(p["category"])]
                   for p in archived_result["objects"]]).reshape(-1, 6)
    return (match_targets(targets, vp, score_eligible(vp, row["supervised_classes"], roi)),
            match_targets(targets, ap, score_eligible(ap, row["supervised_classes"], roi)))


def observe(route_dir, raw, img, canvas_detections, mapped, actual_scoped, frame, geometry,
            supported, roi, thresholds, iou, max_det, batch_size, original_hw, ratio_pad):
    from ultralytics.utils.ops import scale_boxes
    if raw.dtype != torch.float32 or img.dtype != torch.float32 or img.device != torch.device("cuda:0"):
        raise ValueError("Requires FP32 model output and input on CUDA:0")
    boxes, labels, steps, rebuilt = candidate_steps(raw, thresholds, iou, max_det)
    if not torch.equal(rebuilt, canvas_detections):
        raise ValueError(f"Traced candidate IDs do not reproduce real postprocessing: {route_dir}")
    native = as_array(mapped)
    rebuilt_native = rebuilt.clone()
    rebuilt_native[:, :4] = scale_boxes(img.shape[-2:], rebuilt_native[:, :4], original_hw, ratio_pad=ratio_pad)
    if not np.array_equal(as_array(rebuilt_native), native):
        raise ValueError(f"Candidate replay differs from the real native-coordinate output: {route_dir}")
    eligible = score_eligible(native, supported, roi)
    if actual_scoped is not None and not np.array_equal(native[eligible], as_array(actual_scoped)):
        raise ValueError(f"ROI replay differs from the joint validator: {route_dir}")
    raw_cpu, boxes_cpu, labels_cpu = map(as_array, (raw, boxes, labels))
    ids = {name: as_array(value) for name, value in steps.items()}
    targets = frame["targets"]
    matched = match_targets(targets, native, eligible)
    target_rows = [target_evidence(t, raw_cpu, boxes_cpu, labels_cpu, ids, native, eligible,
                                   matched.get(i), geometry, thresholds) for i, t in enumerate(targets)]
    np.savez_compressed(route_dir, raw=raw_cpu, emitted_canvas=as_array(canvas_detections),
                        mapped=native, eligible=eligible, **ids)
    return {"tensor_sha256": checksum(as_array(img)), "tensor_shape": list(img.shape),
            "device": str(img.device), "dtype": str(img.dtype), "forward_batch": batch_size,
            "raw_sha256": checksum(raw_cpu), "raw_shape": list(raw.shape), "geometry_xy": geometry,
            "native_mapping_ratio_pad": ratio_pad, "targets": target_rows, "false_positives": int(eligible.sum() - len(matched)),
            "matched_tiny": sum(targets[i]["input_area"] < 256 for i in matched),
            "tiny_support": sum(t["input_area"] < 256 for t in targets)}


def traced_predictor(base):
    class Capture(base):
        def postprocess(self, preds, img, orig_imgs, **kwargs):
            self.trace_input = img
            self.trace_raw = raw_tensor(preds)[0]
            return super().postprocess(preds, img, orig_imgs, **kwargs)

        def construct_results(self, preds, img, orig_imgs):
            # The predictor maps boxes in place while constructing native results.
            self.trace_canvas = preds[0].clone()
            return super().construct_results(preds, img, orig_imgs)
    return Capture


class Comparison:
    def __init__(self, output, cfg, adapter, manifest_path):
        self.output, self.cfg, self.adapter = output, cfg, adapter
        self.names = ordered_class_names(adapter.model.names)
        self.thresholds = [adapter.class_thresholds[n] for n in self.names]
        archived = json.loads(VAL_ARCHIVE.read_bytes())
        self.val = {Path(r["image"]).resolve(): r for r in archived["frames"]}
        pred = json.loads(ADAPTER_ARCHIVE.read_bytes())
        self.adapter_archive = {(ROOT / r["path"]).resolve(): r["result"] for r in pred["records"]}
        manifest = json.loads(manifest_path.read_bytes())
        rows = [r for r in manifest["images"] if r["split"] == "val"]
        all_paths = {(manifest_path.parent / r["image"]).resolve() for r in rows}
        if len(all_paths) != 289 or all_paths != self.val.keys() or all_paths != self.adapter_archive.keys():
            raise ValueError("Archive/manifest frame identity mismatch")
        if archived["class_confidence_thresholds"] != adapter.class_thresholds:
            raise ValueError("Archive thresholds differ from the deployment calibration")
        self.expected = {(manifest_path.parent / r["image"]).resolve() for r in rows
                         if r["dataset"] == "lost_and_found" or r["condition"] == "night"}
        self.seen = set()
        self.focus = {}
        self.groups = {name: {"obstacle": Counter(), "night": Counter()} for name in ROUTES}
        self.frame_dir = output / "frames"
        self.frame_dir.mkdir()

    def record(self, validator, batch, pos, pred, raw):
        from ultralytics.models.yolo.detect.val import DetectionValidator
        from car_smart_assist.perception.joint_yolo_backend import JointValidator, native_roi

        path = Path(batch["im_file"][pos]).resolve()
        if path not in self.expected:
            return
        if path in self.seen:
            raise ValueError(f"Duplicate validation frame: {path}")
        self.seen.add(path)
        frame = self.val[path]
        pb = validator._prepare_batch(pos, batch)
        row = pb["joint_row"]
        checked_file(path, row["sha256"])
        if row["roi_mask"]:
            checked_file(Path(row["roi_mask"]), row["roi_sha256"])
        roi = native_roi(row, validator.manifest) if row["roi_mask"] else None
        rgb = to_rgb_uint8(path)
        target_classes = as_array(pb["cls"]).reshape(-1)
        target_boxes = as_array(pb["bboxes"]).reshape(-1, 4)
        archived_boxes = np.asarray([t["box"] for t in frame["targets"]]).reshape(-1, 4)
        if not np.array_equal(target_classes, [t["class_id"] for t in frame["targets"]]) or not np.array_equal(target_boxes, archived_boxes):
            raise ValueError(f"GT identity/order differs from archived native targets: {path}")
        result = self.adapter.predict(rgb)
        predictor = self.adapter.model.predictor
        tensor = predictor.trace_input
        archive_v, archive_a = archived_hits(frame, self.adapter_archive[path], self.names, row, roi)
        run_dir = self.frame_dir / path.stem
        run_dir.mkdir()
        meta = {"image": row["image"], "source_shape": list(rgb.shape[:2]), "source_rgb_sha256": checksum(rgb),
                "source_file_sha256": row["sha256"], "supervised_classes": row["supervised_classes"],
                "roi_sha256": row.get("roi_sha256"),
                "archive_hits": {"validator": sorted(archive_v), "adapter": sorted(archive_a)},
                "targets": frame["targets"], "routes": {}}
        size = self.cfg["inference"]["imgsz"]
        native_input = batch["img"][pos:pos + 1]
        (gy, gx), (left, top) = pb["ratio_pad"]
        vg = [float(gx), float(gy), int(left), int(top)]
        ag = geometry_for_adapter(rgb, tensor.shape[-2:], size)
        # Give the validator the same BGR canvas bytes that the real predictor prepares from this RGB array.
        bgr = predictor.pre_transform([np.ascontiguousarray(rgb[..., ::-1])])[0]
        pixels = torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1].transpose(2, 0, 1)))[None]
        independent_input = validator.preprocess({**batch, "img": pixels})["img"]
        meta["common_preprocessing"] = {"independent_validator_tensor_sha256": checksum(as_array(independent_input)),
                                        "equals_predictor_tensor": torch.equal(independent_input, tensor)}
        # Pin the controlled forward even if the two independent normalizations diverge.
        common = tensor.clone()
        cp = dict(pb, imgsz=common.shape[-2:], ratio_pad=None)

        def validation_route(name, data, raw_image, detection, prep, geom, count):
            full = DetectionValidator._prepare_pred(validator, detection, prep)
            scored = validator._prepare_pred(detection, prep)
            meta["routes"][name] = observe(
                run_dir / (name + ".npz"), raw_image, data, detection_tensor(detection), detection_tensor(full),
                detection_tensor(scored), frame, geom, row["supervised_classes"], roi, self.thresholds,
                validator.args.iou, validator.args.max_det, count, rgb.shape[:2], prep["ratio_pad"])

        validation_route("validator_batch", native_input, raw, pred, pb, vg, len(batch["img"]))
        for name, data, prep, geom in (("validator_single", native_input, pb, vg),
                                       ("validator_common", common, cp, ag)):
            replay = validator.trace_model(data, augment=False)
            detection = JointValidator.postprocess(validator, replay)[0]
            validation_route(name, data, raw_tensor(replay)[0], detection, prep, geom, 1)
        emitted = torch.tensor([[*o.bbox, o.confidence, self.names.index(o.category)] for o in result.objects],
                               dtype=torch.float32).reshape(-1, 6)
        meta["routes"]["adapter"] = observe(
            run_dir / "adapter.npz", predictor.trace_raw, tensor, predictor.trace_canvas, emitted, None,
            frame, ag, row["supervised_classes"], roi, self.thresholds, validator.args.iou, validator.args.max_det, 1, rgb.shape[:2], None)
        pixel_checks = {"validator_canvas_from_shared_decode": verify_pixels(rgb, native_input, vg),
                        "adapter_canvas_from_shared_decode": verify_pixels(rgb, tensor, ag)}
        meta["pixel_checks"] = pixel_checks
        group = "obstacle" if row["dataset"] == "lost_and_found" else "night"
        for name, route in meta["routes"].items():
            self.groups[name][group].update(frames=1, tiny_support=route["tiny_support"],
                                           tiny_hits=route["matched_tiny"], fp=route["false_positives"])
        routes = meta["routes"]
        shared = torch.equal(common, tensor)
        raw_equal = routes["validator_common"]["raw_sha256"] == routes["adapter"]["raw_sha256"]
        first_shared_numeric = "forward" if not raw_equal else None
        meta["shared_tensor_equal"] = shared
        meta["shared_raw_equal"] = raw_equal
        for i, target in enumerate(frame["targets"]):
            if group == "obstacle" and target["input_area"] < 256 and i in archive_v and i not in archive_a:
                key = (path.stem.removeprefix("06_Galgenbergstr_40_").removesuffix("_leftImg8bit"), i)
                if key in self.focus:
                    raise ValueError(f"Duplicate historical target {key}")
                counts = {n: r["targets"][i]["counts"] for n, r in routes.items()}
                finding = compare_target((True, False), counts, shared, raw_equal, all(pixel_checks.values()))
                finding["first_shared_numeric_difference"] = first_shared_numeric
                finding["independent_preprocessing_equal"] = meta["common_preprocessing"]["equals_predictor_tensor"]
                finding["first_natural_input_difference"] = (
                    "canvas_shape" if native_input.shape != tensor.shape
                    else "input_pixels" if not torch.equal(native_input, tensor) else None)
                self.focus[key] = {"image": row["image"], "gt_index": i, "box": target["box"],
                                   "per_route": {n: r["targets"][i] for n, r in routes.items()}, **finding}
        write_json(run_dir / "frame.json", meta)

    def finish(self):
        if self.seen != self.expected or self.focus.keys() != TEN:
            raise ValueError("Frame coverage or pinned historical target identities differ")
        for groups in self.groups.values():
            if (groups["obstacle"]["frames"], groups["night"]["frames"]) != (88, 116):
                raise ValueError("Invalid cohort coverage")
        write_json(self.output / "attribution.json", {
            "scope": "single validation site for obstacles; first differing hit eligibility, not unique causation",
            "class_order": self.names, "locked_thresholds": self.thresholds, "metrics": self.groups,
            "focus": [self.focus[key] for key in sorted(TEN)]})


def collect(output):
    import shutil
    settings_dir = output / "settings"
    settings_dir.mkdir()
    shutil.copyfile(ROOT / "artifacts/ultralytics_settings/Arial.ttf", settings_dir / "Arial.ttf")
    os.environ.update(YOLO_CONFIG_DIR=str(settings_dir), YOLO_OFFLINE="true",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8")
    # Keep vendor settings and model plots inside this attempt.
    from ultralytics import YOLO, settings
    from ultralytics.utils.torch_utils import init_seeds
    from car_smart_assist.perception.joint_yolo_backend import JointDataset, JointValidator
    settings.update({"sync": False, "hub": False, "clearml": False, "comet": False, "dvc": False,
                     "mlflow": False, "neptune": False, "raytune": False, "wandb": False, "runs_dir": str(output), "datasets_dir": str(ROOT / "data/external"),
                     "weights_dir": str(output / "weights")})
    init_seeds(42, deterministic=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA:0 unavailable")
    cfg = load_yolo_config(CONFIG)
    cfg["device"] = "cuda:0"
    data = ROOT / cfg["data"]
    manifest = data.parent / "manifest.json"
    ckpt = ROOT / cfg["checkpoint"]
    protected = {ckpt: "dd460b69dc241537b63a8e0a192e80d5e7865f544d899de68908c9db1349a028",
                 calibration_path(ROOT, cfg): "c97ec9b7da3d27c26b9697c762fba5752e71780c18f2124b48f7f6edb4974cd3",
                 manifest: "00de6499e1dab5129e67a6de40395d36f9838f0319fc8439d9f3939a421d8860",
                 VAL_ARCHIVE: "0228bf7eba428ca98196be75f817dc9f4268055a34c2b817a1d46a30a6802686",
                 ADAPTER_ARCHIVE: "1ff1bf541929ece0e55994b99899059bc037a582c8bb68bba89f6401b3e17224"}
    for path, expected in protected.items():
        checked_file(path, expected)
    adapter = YoloDetectionPredictor(YOLO(str(ckpt)), cfg, ROOT)
    adapter.predictor_class = traced_predictor(adapter.predictor_class)
    comparison = Comparison(output, cfg, adapter, manifest)
    write_json(output / "identity.json", {"files": {str(p): d for p, d in protected.items()}, "torch": str(torch.__version__),
               "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0), "half": False,
               "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32,
               "deterministic": torch.are_deterministic_algorithms_enabled()})

    class CaptureValidator(JointValidator):
        postprocess_mode = YOLO_LOCKED_MODE
        locked_confidence = adapter.confidence
        class_thresholds = adapter.class_thresholds

        def init_metrics(self, model):
            super().init_metrics(model)
            self.trace_model = model

        def postprocess(self, predictions):
            self.batch_raw = raw_tensor(predictions)
            return super().postprocess(predictions)

        def update_metrics(self, preds, batch):
            for i, pred in enumerate(preds):
                comparison.record(self, batch, i, pred, self.batch_raw[i])
            super().update_metrics(preds, batch)

    try:
        with detection_data_scope(ROOT, data, directory=output) as (yaml_path, _, _):
            with patch.object(JointDataset, "cache_labels", side_effect=RuntimeError("Frozen validation cache unavailable")):
                YOLO(str(ckpt)).val(data=str(yaml_path), validator=CaptureValidator, split="val", device="0",
                                    imgsz=cfg["inference"]["imgsz"], batch=cfg["train"]["batch"], workers=0,
                                    iou=cfg["inference"]["iou"], max_det=cfg["inference"]["max_det"],
                                    half=False, plots=False, project=str(output), name="validator")
        comparison.finish()
    finally:
        for path, expected in protected.items():
            checked_file(path, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    destination = parser.parse_args().output_dir.resolve()
    if not destination.is_relative_to(BASE.resolve()) or destination == BASE.resolve():
        parser.error("Choose a new directory under the independent diagnostic report root")
    destination.mkdir(parents=True, exist_ok=False)
    collect(destination)
