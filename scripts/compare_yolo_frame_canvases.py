"""Paired, opt-in B=1 canvas experiment. Both arms use the deployed model and thresholds."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from car_smart_assist.config.detection import load_yolo_config
from car_smart_assist.data.image_input import to_rgb_uint8
from car_smart_assist.perception import detection_yolo
from car_smart_assist.perception.detection_candidate_trace import match_targets, overlaps, score_eligible
from car_smart_assist.perception.yolo_postprocess import calibration_path, ordered_class_names
from car_smart_assist.perception.yolo_validator_canvas import with_validator_canvas

ARMS = ("current", "validator_canvas")
CONFIG = ROOT / "configs/model/yolo_detection.yaml"
REPORT_ROOT = ROOT / "artifacts/reports/yolo_frame_canvas_20261127"
REFERENCE = ROOT / "artifacts/reports/yolo_entry_attribution_20261127/attempt-qzrojjt0/quality"
SAMPLES = ROOT / "AI_Skills/Reviews/yolo_baseline_profile_20261105/images.json"
WEIGHT = "dd460b69dc241537b63a8e0a192e80d5e7865f544d899de68908c9db1349a028"
CALIBRATION = "c97ec9b7da3d27c26b9697c762fba5752e71780c18f2124b48f7f6edb4974cd3"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)


def observation_class(base):
    class Observe(base):
        def postprocess(self, preds, img, orig_imgs, **kwargs):
            self.tensor_shape = list(img.shape)
            self.tensor_sha256 = hashlib.sha256(img.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            return super().postprocess(preds, img, orig_imgs, **kwargs)

        def construct_result(self, pred, img, orig_img, img_path):
            self.canvas_boxes = pred.detach().cpu().clone().tolist()
            return super().construct_result(pred, img, orig_img, img_path)
    return Observe


def select_arm(detector, arm, observe=False):
    if arm == "validator_canvas":
        detector.predictor_class = with_validator_canvas(detector.predictor_class)
    elif arm != "current":
        raise ValueError(f"Unknown canvas arm: {arm}")
    if observe:
        detector.predictor_class = observation_class(detector.predictor_class)
    return detector


def identity(detector):
    import torch

    engine = detector.model.predictor.model
    ckpt = Path(detector.model.ckpt_path).resolve()
    calibration = calibration_path(ROOT, detector.cfg)
    if sha(ckpt) != WEIGHT or sha(calibration) != CALIBRATION or engine.fp16 or str(engine.device) != "cuda:0":
        raise ValueError("Unexpected active checkpoint, calibration, device or precision")
    return {"checkpoint_sha256": WEIGHT, "calibration_sha256": CALIBRATION, "device": str(engine.device),
            "precision": "fp32", "class_thresholds": detector.class_thresholds, "confidence": detector.confidence,
            "iou": detector.cfg["inference"]["iou"], "max_det": detector.cfg["inference"]["max_det"],
            "nominal_size": detector.cfg["inference"]["imgsz"], "stride": int(engine.stride),
            "gpu": torch.cuda.get_device_name(engine.device), "deterministic": torch.are_deterministic_algorithms_enabled(),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32}


def predict_frame(detector, rgb, names, reference, targets, supervised, roi):
    result = detector.predict(rgb)
    if not result.object_detection_available or not result.road_obstacle_detection_available:
        raise RuntimeError("Detector unavailable")
    predictor = detector.model.predictor
    if predictor.tensor_sha256 != reference["tensor_sha256"] or predictor.tensor_shape != reference["tensor_shape"]:
        raise ValueError("Actual predictor input differs from its frozen reference canvas")
    native = np.array([[*o.bbox, o.confidence, names.index(o.category)] for o in result.objects],
                      dtype=np.float32).reshape(-1, 6)
    eligible = score_eligible(native, supervised, roi)
    matches = match_targets(targets, native, eligible)
    return {"tensor_sha256": predictor.tensor_sha256, "shape": predictor.tensor_shape,
            "canvas_detections": predictor.canvas_boxes, "native_detections": native.tolist(),
            "eligible": np.flatnonzero(eligible).tolist(), "matches": {str(i): p for i, p in matches.items()},
            "fp": int(eligible.sum() - len(matches))}


def target_detail(result, target, index):
    detections = result["native_detections"]
    eligible = [p for p in result["eligible"] if detections[p][5] == target["class_id"]]
    match = result["matches"].get(str(index))
    best = None
    if eligible:
        ious = overlaps(target["box"], [detections[p][:4] for p in eligible])
        best = float(ious.max())
    return {"hit": match is not None, "matched_score": None if match is None else detections[match][4],
            "matched_iou": None if match is None else float(overlaps(target["box"], [detections[match][:4]])[0]),
            "best_same_class_final_iou": best}


def quality(output):
    from car_smart_assist.perception.joint_yolo_backend import native_roi

    cfg = load_yolo_config(CONFIG)
    cfg["device"] = "cuda:0"
    manifest_file = (ROOT / cfg["data"]).parent / "manifest.json"
    manifest = read(manifest_file)
    selected = {row["image"]: row for row in manifest["images"] if row["split"] == "val" and
                (row["dataset"] == "lost_and_found" or row["condition"] == "night")}
    index = {(f["image"], f["gt_index"]): f for f in read(REFERENCE / "attribution.json")["focus"]}
    detectors = {arm: select_arm(detection_yolo.YoloDetectionPredictor.from_config(cfg, ROOT), arm, True)
                 for arm in ARMS}
    names = [c["name"] for c in manifest["classes"]]
    if any(ordered_class_names(det.model.names) != names for det in detectors.values()):
        raise ValueError("Model and annotation class order differs")
    totals = {arm: {"obstacle": Counter(), "night": Counter()} for arm in ARMS}
    tiny_changes = {"obstacle": Counter(), "night": Counter()}
    focus = []
    with (output / "frames.jsonl").open("x", encoding="utf-8") as stream:
        for number, (image, row) in enumerate(sorted(selected.items())):
            path = manifest_file.parent / image
            ref = read(REFERENCE / "frames" / path.stem / "frame.json")
            if ref["image"] != image or ref["source_file_sha256"] != row["sha256"]:
                raise ValueError(f"Historical frame identity mismatch: {image}")
            rgb = to_rgb_uint8(path)
            if hashlib.sha256(rgb.tobytes()).hexdigest() != ref["source_rgb_sha256"]:
                raise ValueError(f"Different decoded image: {image}")
            rgb.setflags(write=False)
            group = "obstacle" if row["dataset"] == "lost_and_found" else "night"
            roi = native_roi(row, manifest) if row["roi_mask"] else None
            targets = ref["targets"]
            record = {"image": image, "group": group, "source_hw": list(rgb.shape[:2]), "arms": {}}
            for arm in (ARMS if number % 2 == 0 else reversed(ARMS)):
                route = "adapter" if arm == "current" else "validator_single"
                result = predict_frame(detectors[arm], rgb, names, ref["routes"][route],
                                       targets, row["supervised_classes"], roi)
                record["arms"][arm] = result
                tiny = [i for i, gt in enumerate(targets) if gt["input_area"] < 256]
                totals[arm][group].update(images=1, tiny_support=len(tiny), tiny_hits=sum(
                    str(i) in result["matches"] for i in tiny), fp=result["fp"])
            for i, gt in enumerate(targets):
                if gt["input_area"] >= 256:
                    continue
                current, candidate = (str(i) in record["arms"][a]["matches"] for a in ARMS)
                change = ("both" if candidate else "lost") if current else ("recovered" if candidate else "neither")
                tiny_changes[group][change] += 1
                if (image, i) in index:
                    if gt["box"] != index[(image, i)]["box"]:
                        raise ValueError("Historical target box mismatch")
                    focus.append({"image": image, "gt_index": i, "box": gt["box"], "outcome": change,
                                  **{a: target_detail(record["arms"][a], gt, i) for a in ARMS}})
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    if len(index) != 10 or {(f["image"], f["gt_index"]) for f in focus} != set(index):
        raise ValueError("Incomplete coverage of the ten archived target identities")
    identities = {a: identity(d) for a, d in detectors.items()}
    if identities["current"] != identities["validator_canvas"]:
        raise ValueError("Arms did not use identical numerical conditions")
    for arm in ARMS:
        for values in totals[arm].values():
            values["fp_per_image"] = values["fp"] / values["images"]
    deltas = {g: {k: totals["validator_canvas"][g][k] - totals["current"][g][k]
                  for k in ("tiny_hits", "fp", "fp_per_image")} for g in ("obstacle", "night")}
    write(output / "quality.json", {"focus": focus, "totals": totals, "tiny_transitions": tiny_changes,
                                    "candidate_minus_current": deltas,
                                    "identity": identities["current"], "frame_count": len(selected)})


def latency_metrics(values):
    if not values:
        return {"frames": 0, "fps": None, "p95_ms": None}
    times = np.asarray(values, dtype=np.float64)
    if not np.isfinite(times).all() or np.any(times <= 0):
        raise ValueError("Invalid measured wall time")
    return {"frames": len(values), "fps": float(1000 * len(times) / times.sum()),
            "p95_ms": float(np.quantile(times, 0.95, method="linear"))}


def paired_metrics(times):
    result = {a: latency_metrics(times[a]) for a in ARMS}
    if len(times["current"]) != len(times["validator_canvas"]):
        raise ValueError("Unpaired timings")
    result["candidate_minus_current"] = {
        k: (result["validator_canvas"][k] - result["current"][k]) if times["current"] else None
        for k in ("fps", "p95_ms")}
    return result


def steady_frames(records, mode):
    selected = {}
    for r in records:
        if r["phase"] != "steady" or r["input_mode"] != mode:
            continue
        key = (r["iteration"], r["input_index"], r["input_name"])
        if r["actual_batch_size"] != 1 or key in selected:
            raise ValueError("Invalid or duplicate single-frame timing")
        selected[key] = r
    return selected


def speed_comparison(rounds):
    """Use common healthy, non-blind frame identities for paired deltas in each round."""
    pooled = {m: {a: [] for a in ARMS} for m in ("arrays", "paths")}
    reports = []
    for arms in rounds:
        pair = {}
        for mode in pooled:
            records = {arm: steady_frames(arms[arm], mode) for arm in ARMS}
            current, candidate = (records[a] for a in ARMS)
            if current.keys() != candidate.keys():
                raise ValueError("Different benchmark frame identities")
            common = [key for key in current if current[key]["full_perception_success"]
                      and candidate[key]["full_perception_success"]]
            times = {a: [records[a][k]["batch_wall_ms"] for k in common] for a in ARMS}
            pair[mode] = paired_metrics(times)
            pair[mode]["counts"] = {
                a: {"attempted": len(items), "blind": sum(r["blind"] for r in items.values()),
                    "failed": sum(not r["route_success"] for r in items.values()),
                    "full": sum(r["full_perception_success"] for r in items.values())}
                for a, items in records.items()}
            for a in ARMS:
                pooled[mode][a].extend(times[a])
        reports.append(pair)
    return {"rounds": reports, "pooled": {m: paired_metrics(times) for m, times in pooled.items()},
            "scope": "paired steady-state B=1 full routes, grouped by input mode; linear raw-sample P95"}


def benchmark(output, arm):
    import benchmark_pipeline

    detectors = []
    original = detection_yolo.YoloDetectionPredictor.from_config

    def factory(cfg, root):
        detector = select_arm(original(cfg, root), arm)
        detectors.append(detector)
        return detector

    with patch.object(detection_yolo.YoloDetectionPredictor, "from_config", staticmethod(factory)):
        code = benchmark_pipeline.main(["--image-list", str(SAMPLES), "--device", "cuda:0", "--batch-size", "1",
                                        "--warmup", "2", "--repeats", "5", "--target-fps", "30",
                                        "--output-dir", str(output / "pipeline")])
    if code or len(detectors) != 1 or not isinstance(detectors[0].model.predictor, detectors[0].predictor_class):
        raise RuntimeError(f"Full-pipeline benchmark or detector selection failed for {arm}")
    write(output / "arm.json", {"arm": arm, "identity": identity(detectors[0]), "quality_capture": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("quality", "benchmark"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.mode == "benchmark") != (args.arm is not None):
        parser.error("Supply an arm only for the benchmark")
    output = args.output_dir.resolve()
    if not output.is_relative_to(REPORT_ROOT.resolve()) or output == REPORT_ROOT.resolve():
        parser.error("Use a new independent canvas comparison directory")
    output.mkdir(parents=True, exist_ok=False)
    settings = output / "settings"
    settings.mkdir()
    shutil.copyfile(ROOT / "artifacts/ultralytics_settings/Arial.ttf", settings / "Arial.ttf")
    os.environ.update(YOLO_CONFIG_DIR=str(settings), YOLO_OFFLINE="true", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    import torch
    from ultralytics.utils.torch_utils import init_seeds
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA:0 is required")
    init_seeds(42, deterministic=True)
    # Keep the project loader's settings updates in this attempt's private directory.
    with patch.object(detection_yolo, "configure_yolo_environment", lambda root: None):
        if args.mode == "quality":
            quality(output)
        else:
            benchmark(output, args.arm)


if __name__ == "__main__":
    main()
