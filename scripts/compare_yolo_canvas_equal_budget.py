"""Calibration-only obstacle thresholds and locked paired evaluation on five Lost & Found sites."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch

from compare_yolo_canvas_sites import (
    ARMS, CALIBRATION, CONFIG, DATA, MANIFEST_SHA, ROOT, SITE_SUPPORT, WEIGHT,
    calibration_path, detection_yolo, frame_counts, identity, load_yolo_config, native_targets,
    ordered_class_names, predict_site_frame, read, select_arm, select_sites, sha, summarize, write,
)
from car_smart_assist.config.detection import YOLO_SWEEP_CONFIDENCE
from car_smart_assist.perception.yolo_postprocess import detection_predictor_class

BASE = ROOT / "artifacts/reports/yolo_canvas_equal_budget_20261128"
PREVIOUS = ROOT / "artifacts/reports/yolo_canvas_five_sites_20261128/attempt-_nf2fk9o/quality/frames.jsonl"
PREVIOUS_SHA = "86ab59189653318a5d438603274542500fe4f50047d56f98787207cb04109af1"
CAL_SITE = "10_Schlossberg_9"
OBSTACLE = "road_obstacle"
OUTCOMES = ("both", "gained", "lost", "neither")


def calibration_rows(manifest):
    rows = [r for r in manifest["images"] if r["dataset"] == "lost_and_found"]
    selected = [r for r in rows if r["split"] == "calibration"]
    others = [r for r in rows if r["split"] != "calibration"]
    if not selected or any(r["sequence"] != CAL_SITE or r["official_split"] != "train"
                           or not r["roi_mask"] or r["supervised_classes"] != [8] for r in selected):
        raise ValueError("Unexpected calibration cohort or obstacle supervision")
    for key in ("sequence", "sha256", "image"):
        values = {r[key] for r in selected}
        if values.intersection(r[key] for r in others):
            raise ValueError(f"Calibration split overlaps another split on {key}")
        if key != "sequence" and len(values) != len(selected):
            raise ValueError(f"Duplicate calibration {key}")
    return sorted(selected, key=lambda r: r["image"])


def budget_threshold(false_scores, image_count):
    """Return the lowest feasible FP32 operating point with an inclusive score comparison."""
    if image_count <= 0:
        raise ValueError("Calibration needs at least one valid ROI image")
    floor = np.float32(YOLO_SWEEP_CONFIDENCE)
    scores = np.asarray(false_scores, dtype=np.float32)
    if scores.ndim != 1 or not np.all(np.isfinite(scores) & (scores >= floor) & (scores <= 1)):
        raise ValueError("Unexpected calibration false-positive score")
    limit = image_count // 10
    if len(scores) <= limit:
        return float(floor)
    # Keep entire equal-score groups. Excluding the first unaffordable FP is necessary and sufficient.
    cutoff = np.sort(scores)[-(limit + 1)]
    if cutoff == 1:
        raise ValueError("No feasible obstacle threshold at or below 1")
    return float(np.nextafter(cutoff, np.float32(1)))


def make_detectors(cfg, names, thresholds):
    result = {}
    for arm in ARMS:
        det = detection_yolo.YoloDetectionPredictor.from_config(cfg, ROOT)
        if ordered_class_names(det.model.names) != names or names[8] != OBSTACLE:
            raise ValueError("Changed checkpoint class order")
        det.class_thresholds = {**det.class_thresholds, OBSTACLE: thresholds[arm]}
        det.predictor_class = detection_predictor_class(det.confidence, det.class_thresholds)
        result[arm] = select_arm(det, arm, observe=True)
    return result


def conditions(detectors, thresholds):
    arms = {a: identity(detectors[a]) for a in ARMS}
    common = []
    for arm in ARMS:
        values = dict(arms[arm]["class_thresholds"])
        if values.pop(OBSTACLE) != thresholds[arm]:
            raise ValueError("Unexpected runtime obstacle threshold")
        common.append({**arms[arm], "class_thresholds": values})
    if common[0] != common[1]:
        raise ValueError("Numerical conditions other than obstacle threshold differ")
    return arms


def frame_stream(rows, manifest, detectors, names, path):
    with path.open("x", encoding="utf-8") as stream:
        for number, row in enumerate(rows):
            if sha(DATA / row["image"]) != row["sha256"] or sha(Path(row["roi_mask"])) != row["roi_sha256"]:
                raise ValueError(f"Input bytes changed: {row['image']}")
            frame = predict_site_frame(row, manifest, detectors, names, number, report_roi_validity=True)
            stream.write(json.dumps(frame, allow_nan=False) + "\n")
            yield frame


def operating_point(arm, threshold):
    """Eligible obstacles, assigned GTs and FP scores at a score prefix of this frame."""
    by_detection = {p: gt for gt, p in arm["matches"].items()}
    boxes = arm["native_detections"]
    selected = [p for p in arm["eligible"] if boxes[p][4] >= threshold]
    return ([(boxes[p], by_detection.get(p)) for p in selected],
            [boxes[p][4] for p in selected if p not in by_detection])


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def calibrate(output, manifest, cfg, names):
    rows = calibration_rows(manifest)
    targets = [t for row in rows for t in native_targets(row["boxes"], (1024, 2048), (480, 960))]
    if (len(rows), len(targets), sum(t["input_area"] < 256 for t in targets)) != (87, 134, 85):
        raise ValueError("Calibration support differs from the preregistered manifest")
    floor = {a: float(np.float32(YOLO_SWEEP_CONFIDENCE)) for a in ARMS}
    detectors = make_detectors(cfg, names, floor)
    false_scores = {a: [] for a in ARMS}
    sweep_path = output / "calibration_sweep.jsonl"
    for frame in frame_stream(rows, manifest, detectors, names, sweep_path):
        if not frame["valid_roi"]:
            raise ValueError("Preregistered 87 valid calibration ROIs changed")
        for a in ARMS:
            false_scores[a].extend(operating_point(frame["arms"][a], floor[a])[1])
    conditions(detectors, floor)
    del detectors
    thresholds = {a: budget_threshold(false_scores[a], len(rows)) for a in ARMS}
    detectors = make_detectors(cfg, names, thresholds)
    counts = {a: Counter(fp=0, hits=0, tiny_hits=0) for a in ARMS}
    replay_path = output / "calibration_locked.jsonl"
    replay = frame_stream(rows, manifest, detectors, names, replay_path)
    for original, frame in zip(json_lines(sweep_path), replay, strict=True):
        if frame["image"] != original["image"]:
            raise ValueError("Calibration replay frame differs")
        for a in ARMS:
            observed = frame["arms"][a]
            expected, _ = operating_point(original["arms"][a], thresholds[a])
            actual, actual_fp = operating_point(observed, 0)
            if actual != expected or observed["fp"] != len(actual_fp):
                raise ValueError(f"Locked calibration does not replay the selected operating point: {frame['image']} {a}")
            counts[a].update(fp=observed["fp"], hits=len(observed["matches"]),
                             tiny_hits=sum(frame["targets"][int(i)]["input_area"] < 256 for i in observed["matches"]))
    if any(10 * c["fp"] > len(rows) for c in counts.values()):
        raise ValueError("Locked replay exceeded calibration budget")
    lock = {"split": "calibration", "sites": [CAL_SITE], "valid_images": len(rows), "gt": len(targets),
            "tiny": 85, "fp_per_image_budget": 0.1, "max_fp": len(rows) // 10, "thresholds": thresholds,
            "counts": counts, "identity": conditions(detectors, thresholds), "manifest_sha256": MANIFEST_SHA,
            "sweep_sha256": sha(sweep_path), "calibration_locked_sha256": sha(replay_path)}
    path = output / "threshold_lock.json"
    write(path, lock)
    return sha(path)


def outcome(current, trial):
    if current:
        return "both" if trial else "lost"
    return "gained" if trial else "neither"


def transitions(old, new):
    if any(old[k] != new[k] for k in ("image", "site", "source_file_sha256", "targets")):
        raise ValueError("Archived and live frame or target identity differs")
    pairs = Counter()
    for i, target in enumerate(new["targets"]):
        if target["input_area"] < 256:
            states = [outcome(*(str(i) in f["arms"][a]["matches"] for a in ARMS)) for f in (old, new)]
            pairs[tuple(states)] += 1
    return pairs


def retention(pairs):
    table = {old: {new: pairs[old, new] for new in OUTCOMES} for old in OUTCOMES}
    old_net = sum(table["gained"].values()) - sum(table["lost"].values())
    net = sum(row["gained"] - row["lost"] for row in table.values())
    return {"old_to_new": table, "old_net": old_net, "new_net": net, "change": net - old_net,
            "net_retention_ratio": net / old_net if old_net else None}


def evaluate(output, lock_digest, manifest, cfg, names):
    lock_path = output / "threshold_lock.json"
    contents = lock_path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != lock_digest:
        raise ValueError("Threshold lock changed")
    lock = json.loads(contents)
    thresholds = lock["thresholds"]
    rows = select_sites(manifest)
    if sha(PREVIOUS) != PREVIOUS_SHA:
        raise ValueError("Historical paired-target archive changed")
    detectors = make_detectors(cfg, names, thresholds)
    counts, pairs = defaultdict(Counter), defaultdict(Counter)
    frames = frame_stream(rows, manifest, detectors, names, output / "test_frames.jsonl")
    for old, frame in zip(json_lines(PREVIOUS), frames, strict=True):
        site = frame["site"]
        pairs[site].update(transitions(old, frame))
        counts[site].update(frame_counts(frame["targets"], frame["arms"]))
        counts[site].update(valid_roi_images=int(frame["valid_roi"]))
    if any((counts[s]["images"], counts[s]["gt"], counts[s]["tiny"]) != support for s, support in SITE_SUPPORT.items()):
        raise ValueError("Five-site support changed")
    if conditions(detectors, thresholds) != lock["identity"] or sha(lock_path) != lock_digest:
        raise ValueError("Calibration and five-site runtime identities differ")
    total_pairs = sum(pairs.values(), Counter())
    previous = {state: sum(n for (old, _), n in total_pairs.items() if old == state) for state in OUTCOMES}
    if previous != dict(both=324, gained=171, lost=8, neither=580):
        raise ValueError("Archived historical target partitions differ")
    report = summarize(counts)
    report.update(lock_sha256=lock_digest, previous_sha256=PREVIOUS_SHA, thresholds=thresholds,
                  retention=retention(total_pairs), retention_by_site={s: retention(p) for s, p in pairs.items()})
    write(output / "quality.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir.resolve()
    if not output.is_relative_to(BASE.resolve()) or output == BASE.resolve():
        parser.error("Use a fresh run directory under the equal-budget report root")
    output.mkdir(parents=True, exist_ok=False)
    settings = output / "settings"
    settings.mkdir()
    shutil.copyfile(ROOT / "artifacts/ultralytics_settings/Arial.ttf", settings / "Arial.ttf")
    os.environ.update(YOLO_CONFIG_DIR=str(settings), YOLO_OFFLINE="true", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    from ultralytics.utils.torch_utils import init_seeds
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA:0 required")
    init_seeds(42, deterministic=True)
    cfg = load_yolo_config(CONFIG)
    cfg["device"] = "cuda:0"
    manifest_path = DATA / "manifest.json"
    if (sha(manifest_path), sha(ROOT / cfg["checkpoint"]), sha(calibration_path(ROOT, cfg))) != (
            MANIFEST_SHA, WEIGHT, CALIBRATION):
        raise ValueError("Frozen input, weights or deployment calibration changed")
    manifest = read(manifest_path)
    names = [c["name"] for c in manifest["classes"]]
    with patch.object(detection_yolo, "configure_yolo_environment", lambda root: None):
        digest = calibrate(output, manifest, cfg, names)
        evaluate(output, digest, manifest, cfg, names)


if __name__ == "__main__":
    main()
