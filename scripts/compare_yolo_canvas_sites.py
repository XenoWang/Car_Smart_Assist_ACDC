"""Frozen same-image comparison of the two reviewed YOLO canvases on official L&F test sites."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import shutil
from unittest.mock import patch

import cv2
import numpy as np
import torch

from compare_yolo_frame_canvases import (
    ARMS, CALIBRATION, CONFIG, ROOT, WEIGHT, calibration_path, detection_yolo, identity,
    load_yolo_config, ordered_class_names, predict_frame, read, select_arm, sha, to_rgb_uint8, write,
)

BASE = ROOT / "artifacts/reports/yolo_canvas_five_sites_20261128"
DATA = ROOT / "data/processed/acdc_lost_and_found_yolo"
MANIFEST_SHA = "00de6499e1dab5129e67a6de40395d36f9838f0319fc8439d9f3939a421d8860"
SITE_SUPPORT = {
    "02_Hanns_Klemm_Str_44": (371, 468, 327),
    "04_Maurener_Weg_8": (248, 422, 261),
    "05_Schafgasse_1": (304, 327, 194),
    "07_Festplatz_Flugfeld": (137, 304, 198),
    "15_Rechbergstr_Deckenpfronn": (143, 203, 103),
}


def select_sites(manifest):
    source = [r for r in manifest["images"] if r["dataset"] == "lost_and_found"]
    test = [r for r in source if r["split"] == "test"]
    development = [r for r in source if r["split"] in ("train", "val", "calibration")]
    if any(r["official_split"] != "test" or not r["roi_mask"] or r["supervised_classes"] != [8] for r in test):
        raise ValueError("Unexpected official test supervision")
    if {r["sequence"] for r in test} & {r["sequence"] for r in development}:
        raise ValueError("Test site overlaps development")
    if {r["sha256"] for r in test} & {r["sha256"] for r in development}:
        raise ValueError("Test pixels overlap development")
    if len({r["image"] for r in test}) != len(test):
        raise ValueError("Duplicate frame path")
    if Counter(r["sequence"] for r in test) != {k: v[0] for k, v in SITE_SUPPORT.items()}:
        raise ValueError("Official five-site cohort changed")
    return sorted(test, key=lambda r: (r["sequence"], r["image"]))


def native_targets(boxes, original_hw, content_hw):
    height, width = original_hw
    content_h, content_w = content_hw
    targets = []
    for label, xc, yc, bw, bh in boxes:
        if label != 8 or min(bw, bh) <= 0:
            raise ValueError("Expected labeled road obstacle")
        targets.append({"class_id": 8,
                        "box": [(xc - bw / 2) * width, (yc - bh / 2) * height,
                                (xc + bw / 2) * width, (yc + bh / 2) * height],
                        "input_area": (bw * content_w) * (bh * content_h)})
    return targets


def expected_input(pixels):
    """Build the normalized reference directly, independently of either predictor's preprocess."""
    from hashlib import sha256

    chw = np.ascontiguousarray(pixels.transpose(2, 0, 1))
    tensor = torch.from_numpy(chw).unsqueeze(0).to("cuda:0", dtype=torch.float32).div_(255)
    return {"tensor_shape": list(tensor.shape), "tensor_sha256": sha256(tensor.cpu().numpy().tobytes()).hexdigest()}


def frame_counts(targets, arms):
    tiny = {str(i) for i, t in enumerate(targets) if t["input_area"] < 256}
    current = tiny.intersection(arms["current"]["matches"])
    trial = tiny.intersection(arms["validator_canvas"]["matches"])
    return Counter(images=1, gt=len(targets), tiny=len(tiny), both=len(current & trial),
                   gained=len(trial - current), lost=len(current - trial), neither=len(tiny - (current | trial)),
                   current_fp=arms["current"]["fp"], trial_fp=arms["validator_canvas"]["fp"])


def measures(counts):
    if not counts["images"] or not counts["tiny"]:
        raise ValueError("Predeclared site has no measurable denominator")
    result = dict(counts)
    valid_images = counts.get("valid_roi_images", counts["images"])
    if not 0 < valid_images <= counts["images"]:
        raise ValueError("No usable ROI denominator for this cohort")
    for arm, hits, fp in (("current", counts["both"] + counts["lost"], counts["current_fp"]),
                          ("validator_canvas", counts["both"] + counts["gained"], counts["trial_fp"])):
        result[arm] = {"tiny_hits": hits, "tiny_recall": hits / counts["tiny"],
                       "fp": fp, "fp_per_image": fp / valid_images,
                       "within_research_budget": 10 * fp <= valid_images}
        if "valid_roi_images" in counts:
            result[arm]["fp_per_listed_image"] = fp / counts["images"]
    result["delta_recall_pp"] = 100 * (counts["gained"] - counts["lost"]) / counts["tiny"]
    result["delta_fp"] = counts["trial_fp"] - counts["current_fp"]
    return result


def summarize(counts_by_site):
    overall = Counter()
    for counts in counts_by_site.values():
        overall.update(counts)
    sites = {site: measures(counts) for site, counts in sorted(counts_by_site.items())}
    macro = {arm: {k: sum(site[arm][k] for site in sites.values()) / len(sites)
                   for k in ("tiny_recall", "fp_per_image")} for arm in ARMS}
    macro["delta_recall_pp"] = 100 * (macro["validator_canvas"]["tiny_recall"] - macro["current"]["tiny_recall"])
    return {"sites": sites, "micro": measures(overall), "macro": macro,
            "site_directions": {k: sum(fn(s["gained"] - s["lost"]) for s in sites.values()) for k, fn in
                                (("improved", lambda d: d > 0), ("tied", lambda d: d == 0),
                                 ("worse", lambda d: d < 0))}}


def predict_site_frame(row, manifest, detectors, names, number, *, report_roi_validity=False):
    from car_smart_assist.perception.joint_yolo_backend import native_roi

    image = row["image"]
    rgb = to_rgb_uint8(DATA / image)
    if rgb.shape != (1024, 2048, 3):
        raise ValueError(f"Unexpected Lost & Found frame dimensions: {image}")
    rgb.setflags(write=False)
    content = cv2.resize(rgb, (960, 480), interpolation=cv2.INTER_LINEAR)
    padded = np.pad(content, ((16, 16), (16, 16), (0, 0)), constant_values=114)
    reference = {"current": expected_input(content), "validator_canvas": expected_input(padded)}
    targets = native_targets(row["boxes"], rgb.shape[:2], content.shape[:2])
    roi = native_roi(row, manifest)
    if roi.shape != rgb.shape[:2]:
        raise ValueError(f"Invalid native ROI: {image}")
    arms = {}
    for a in (ARMS if number % 2 == 0 else reversed(ARMS)):
        arms[a] = predict_frame(detectors[a], rgb, names, reference[a], targets, [8], roi)
    frame = {"image": image, "site": row["sequence"], "source_file_sha256": row["sha256"],
             "targets": targets, "arms": arms}
    if report_roi_validity:
        frame["valid_roi"] = bool(roi.any())
    return frame


def collect(output):
    cfg = load_yolo_config(CONFIG)
    cfg["device"] = "cuda:0"
    manifest_path = DATA / "manifest.json"
    if (sha(manifest_path), sha(ROOT / cfg["checkpoint"]), sha(calibration_path(ROOT, cfg))) != (
        MANIFEST_SHA, WEIGHT, CALIBRATION
    ):
        raise ValueError("Frozen export, checkpoint or calibration identity changed")
    manifest = read(manifest_path)
    rows = select_sites(manifest)
    detectors = {a: select_arm(detection_yolo.YoloDetectionPredictor.from_config(cfg, ROOT), a, True) for a in ARMS}
    names = [c["name"] for c in manifest["classes"]]
    if any(ordered_class_names(d.model.names) != names for d in detectors.values()):
        raise ValueError("Class order changed")
    counts = defaultdict(Counter)
    with (output / "frames.jsonl").open("x", encoding="utf-8") as stream:
        for n, row in enumerate(rows):
            frame = predict_site_frame(row, manifest, detectors, names, n)
            counts[row["sequence"]].update(frame_counts(frame["targets"], frame["arms"]))
            stream.write(json.dumps(frame, allow_nan=False) + "\n")
    for site, c in counts.items():
        if (c["images"], c["gt"], c["tiny"]) != SITE_SUPPORT[site]:
            raise ValueError(f"Site annotation support differs: {site}")
    conditions = {a: identity(d) for a, d in detectors.items()}
    if conditions["current"] != conditions["validator_canvas"]:
        raise ValueError("Different conditions between arms")
    write(output / "quality.json", {**summarize(counts), "identity": conditions["current"],
                                    "manifest_sha256": MANIFEST_SHA, "split": "official Lost & Found test",
                                    "scope": "five predefined locations; no threshold selection"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir.resolve()
    if not output.is_relative_to(BASE.resolve()) or output == BASE.resolve():
        parser.error("Use a fresh attempt directory under the five-site report root")
    output.mkdir(parents=True, exist_ok=False)
    settings = output / "settings"
    settings.mkdir()
    shutil.copyfile(ROOT / "artifacts/ultralytics_settings/Arial.ttf", settings / "Arial.ttf")
    os.environ.update(YOLO_CONFIG_DIR=str(settings), YOLO_OFFLINE="true", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    from ultralytics.utils.torch_utils import init_seeds
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA:0 required")
    init_seeds(42, deterministic=True)
    with patch.object(detection_yolo, "configure_yolo_environment", lambda root: None):
        collect(output)


if __name__ == "__main__":
    main()
