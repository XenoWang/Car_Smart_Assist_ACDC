"""Measure the full pipeline under the two locked five-site obstacle operating points."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

from compare_yolo_canvas_sites import DATA, MANIFEST_SHA, SITE_SUPPORT, frame_counts, select_sites
from compare_yolo_frame_canvases import (
    ARMS, ROOT, detection_yolo, identity, ordered_class_names, read, select_arm, sha,
    speed_comparison, steady_frames, write,
)
from car_smart_assist.perception.yolo_postprocess import detection_predictor_class

BASE = ROOT / "artifacts/reports/yolo_locked_canvas_latency_20261128"
QUALITY = ROOT / "artifacts/reports/yolo_canvas_equal_budget_20261128/attempt-9w2gasps/quality"
LOCK_SHA = "ddb676ac7d0f9b615ea5053bd6c197ad0d697651a85ed958ba4e98443a12a314"
FRAMES_SHA = "f9deb81a173b4aa600ecc89affe6d4ba77f389cc474f0876e433bb8fee6329c8"
QUALITY_SHA = "24e5f1c1080a4a299a746beef6821fcc5ec08cef42d49cf158062e40ec201eb7"
ORDERS = (ARMS, ARMS[::-1])
MODES = ("paths", "arrays")


def locked_data():
    manifest_file = DATA / "manifest.json"
    lock_file = QUALITY / "threshold_lock.json"
    if sha(manifest_file) != MANIFEST_SHA or sha(lock_file) != LOCK_SHA:
        raise ValueError("Five-site manifest or threshold lock changed")
    manifest = read(manifest_file)
    sites = {site: {} for site in SITE_SUPPORT}
    for row in select_sites(manifest):
        path = str((DATA / row["image"]).resolve())
        sites[row["sequence"]][path] = row["sha256"]
    return read(lock_file), sites


def configure_detector(detector, arm, lock):
    required = lock["identity"][arm]
    thresholds = {**detector.class_thresholds, "road_obstacle": lock["thresholds"][arm]}
    if thresholds != required["class_thresholds"] or detector.confidence != required["confidence"]:
        raise ValueError("Deployment calibration disagrees with lock")
    detector.class_thresholds = thresholds
    detector.predictor_class = detection_predictor_class(detector.confidence, thresholds)
    return select_arm(detector, arm)


def measure_site(output, arm, site):
    import benchmark_pipeline
    import torch

    settings = output / "settings"
    settings.mkdir()
    shutil.copyfile(ROOT / "artifacts/ultralytics_settings/Arial.ttf", settings / "Arial.ttf")
    os.environ.update(YOLO_CONFIG_DIR=str(settings), YOLO_OFFLINE="true", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    from ultralytics.utils.torch_utils import init_seeds
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA:0 required")
    init_seeds(42, deterministic=True)
    lock, sites = locked_data()
    images = list(sites[site])
    write(output / "images.json", images)
    original = detection_yolo.YoloDetectionPredictor.from_config
    detectors = []

    def factory(cfg, root):
        det = configure_detector(original(cfg, root), arm, lock)
        detectors.append(det)
        return det

    with patch.object(detection_yolo, "configure_yolo_environment", lambda root: None), \
            patch.object(detection_yolo.YoloDetectionPredictor, "from_config", staticmethod(factory)):
        rc = benchmark_pipeline.main(["--image-list", str(output / "images.json"), "--device", "cuda:0",
                                      "--batch-size", "1", "--warmup", "0", "--repeats", "1",
                                      "--target-fps", "30", "--output-dir", str(output / "pipeline")])
        if rc or len(detectors) != 1:
            raise RuntimeError(f"Pipeline benchmark incomplete: {site}, {arm}")
        det = detectors[0]
        # An all-blind site can leave the detector uninitialized. Check its identity outside timing.
        if not isinstance(det.model.predictor, det.predictor_class):
            det.predict(Path(images[0]))
        observed = identity(det)
        if observed != lock["identity"][arm] or not isinstance(det.model.predictor, det.predictor_class):
            raise ValueError("Observed detector differs from archived locked operating point")
        write(output / "arm.json", {"site": site, "arm": arm, "lock_sha256": LOCK_SHA, "identity": observed,
                                    "class_names": ordered_class_names(det.model.names)})


def reference_frames():
    path = QUALITY / "test_frames.jsonl"
    quality_file = QUALITY / "quality.json"
    if sha(path) != FRAMES_SHA or sha(quality_file) != QUALITY_SHA:
        raise ValueError("Archived quality evidence changed")
    summary = read(quality_file)
    if summary["lock_sha256"] != LOCK_SHA:
        raise ValueError("Quality evidence belongs to a different threshold lock")
    archive = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            frame = json.loads(line)
            name = str((DATA / frame["image"]).resolve())
            if name in archive:
                raise ValueError("Repeated quality frame")
            counts = frame_counts(frame["targets"], frame["arms"])
            archive[name] = {"gain": counts["gained"] - counts["lost"], "site": frame["site"],
                             "sha256": frame["source_file_sha256"],
                             **{arm: frame["arms"][arm]["native_detections"] for arm in ARMS}}
    if sum(f["gain"] for f in archive.values()) != summary["retention"]["new_net"]:
        raise ValueError("Archived net hits do not reconcile with target identities")
    return archive, summary["retention"]["new_net"]


def read_timings(directory, arm, site, expected, archive):
    pipeline = directory / "pipeline"
    meta = read(pipeline / "metadata.json")
    info = read(directory / "arm.json")
    if (meta["status"] != "complete" or meta["input_order"] != list(expected) or
            (info["arm"], info["site"], info["lock_sha256"]) != (arm, site, LOCK_SHA)):
        raise ValueError("Incomplete pipeline or mismatched arm, site or input order")
    for i, (name, digest) in enumerate(expected.items()):
        if meta["files"][f"input_{i}"]["sha256"] != digest or archive[name]["sha256"] != digest:
            raise ValueError(f"Frame bytes differ from the quality run: {name}")

    sources = list(expected)
    names = info["class_names"]
    records = []
    for row in read(pipeline / "frames.json")["frames"]:
        if row["phase"] != "steady":
            continue
        name = row["input_name"]
        if name != sources[row["input_index"]] or archive[name]["site"] != site:
            raise ValueError("Timing row belongs to a different source")
        if row["full_perception_success"]:
            detections = [[*o["bbox"], o["confidence"], names.index(o["category"])]
                          for o in row["perception"]["objects"]]
            if detections != archive[name][arm]:
                raise ValueError(f"Full-route predictions differ from the quality run: {arm} {name}")
        records.append({k: row[k] for k in ("phase", "input_mode", "iteration", "input_index", "input_name",
                                            "actual_batch_size", "batch_wall_ms", "full_perception_success",
                                            "route_success", "blind")})
    for mode in MODES:
        expected_keys = {(0, i, name) for i, name in enumerate(sources)}
        if set(steady_frames(records, mode)) != expected_keys:
            raise ValueError("Missing or unexpected steady measurement")
    return records


def summarize_cost(rounds, gains):
    report = speed_comparison(rounds)
    for order, pair, metrics in zip(ORDERS, rounds, report["rounds"], strict=True):
        metrics["order"] = list(order)
        for mode in MODES:
            a, b = (steady_frames(pair[arm], mode) for arm in ARMS)
            common = [k for k in a if a[k]["full_perception_success"] and b[k]["full_perception_success"]]
            metrics[mode]["net_hits_on_common_frames"] = sum(gains[k[2]] for k in common)
    for mode, pool in report["pooled"].items():
        for arm in ARMS:
            row = pool[arm]
            row["meets_30fps_and_p95"] = (row["fps"] >= 30 and row["p95_ms"] <= 1000 / 30) if row["frames"] else None
        for metric in ("fps", "p95_ms"):
            changes = [r[mode]["candidate_minus_current"][metric] for r in report["rounds"]]
            if all(v is not None for v in changes):
                signs = {(v > 0) - (v < 0) for v in changes}
                consistent = len(signs) == 1
            else:
                consistent = None
            pool.setdefault("same_delta_sign_across_orders", {})[metric] = consistent
    return report


def compare(output):
    _, sites = locked_data()
    archive, net_hits = reference_frames()
    if set(archive) != {p for images in sites.values() for p in images}:
        raise ValueError("Benchmark frames differ from the quality cohort")
    gains = {p: row["gain"] for p, row in archive.items()}
    all_rounds = [{arm: [] for arm in ARMS} for _ in ORDERS]
    by_site = {}
    for site, expected in sites.items():
        rounds = []
        for n, order in enumerate(ORDERS):
            pair = {}
            for arm in order:
                dest = output / site / f"round{n + 1}_{arm}"
                print(f"{site} round {n + 1} {arm}", flush=True)
                subprocess.run([sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()),
                                "--site", site, "--arm", arm, "--output-dir", str(dest)], cwd=ROOT, check=True)
                pair[arm] = read_timings(dest, arm, site, expected, archive)
                all_rounds[n][arm].extend(pair[arm])
            rounds.append(pair)
        by_site[site] = summarize_cost(rounds, gains)
    write(output / "comparison.json", {"lock_sha256": LOCK_SHA, "quality_sha256": QUALITY_SHA,
          "quality_net_hits": net_hits, "unique_images": len(archive), "sites": by_site,
          "overall": summarize_cost(all_rounds, gains)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--site", choices=SITE_SUPPORT)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if bool(args.arm) != bool(args.site):
        parser.error("Select both site and arm for a single worker")
    output = args.output_dir.resolve()
    if output == BASE.resolve() or not output.is_relative_to(BASE.resolve()):
        parser.error("Choose a fresh directory below the locked-canvas latency report root")
    output.mkdir(parents=True, exist_ok=False)
    if args.site:
        measure_site(output, args.arm, args.site)
    else:
        compare(output)


if __name__ == "__main__":
    main()
