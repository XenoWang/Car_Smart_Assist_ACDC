"""Plan an independently pinned second night mix without changing the original selection."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from pathlib import Path, PurePosixPath
import re

import numpy as np

from car_smart_assist.data.bdd_night import CLASS_NAMES
from car_smart_assist.data.night_mix import (
    _check_image,
    _checked_json,
    _external,
    _native,
    _sha,
    _totals,
)

OTHER_IDS = (1, 2, 3, 4, 6, 7)
WET = ("rainy", "snowy")
FIELDS = ("car_lt64", "car_64_to_lt256", "car_ge256",
          "person_lt64", "person_64_to_lt256", "person_ge256",
          *(CLASS_NAMES[i] for i in OTHER_IDS))


def _bins(coarse, annotated):
    # Retain the original <256 test exactly and subdivide it at 64.
    small = Counter()
    other = Counter()
    for cls, area in annotated:
        if cls in (0, 5):
            if area < 64:
                small[cls] += 1
        elif cls in OTHER_IDS:
            other[cls] += 1
        else:
            raise ValueError("Unexpected traffic class")
    a, b, c, d = coarse
    return (small[0], a - small[0], b, small[5], c - small[5], d,
            *(other[i] for i in OTHER_IDS))


def _anchor(row):
    return _bins(_native(row), ((c, w * 960 * h * 540) for c, _, _, w, h in row["boxes"]))


def _donor(row):
    def areas():
        for label in row["targets"]:
            x, y, r, b = label["box"]
            yield label["class_id"], (r - x) * (b - y) * 9 / 16

    return _bins(_external(row), areas())


def _coarse(v):
    return v[0] + v[1], v[2], v[3] + v[4], v[5]


def _profile(v):
    return (*v, int(sum(v[3:6]) > 0), int(v[3] + v[4] > 0), int(not any(v[:6])))


def _totals_v2(vectors):
    return tuple(map(sum, zip(*map(_profile, vectors))))


def _weather(frame):
    return frame["weather"] or "undefined"


def _wet_counts(rows):
    result = {w: [0, 0, 0] for w in WET}
    for r in rows:
        if r["weather"] in WET:
            counts = result[r["weather"]]
            bins = _donor(r)
            tiny = bins[3] + bins[4]
            counts[0] += int(tiny > 0)
            counts[1] += tiny
            counts[2] += int(bins[3] > 0)
    return result


def _prefix_options(candidates, cap, weather):
    # Only identical options within a prefix are interchangeable. Choosing a single
    # file before the optimization would discard rare objects in many prefixes.
    options = defaultdict(dict)
    for r in sorted(candidates, key=lambda x: hashlib.sha256(x["image"].encode()).digest()):
        w = _weather(r)
        if not weather[w]:
            continue
        v = _donor(r)
        if any(a > b for a, b in zip(_coarse(v), cap, strict=True)):
            continue
        prefix = r["clip_id"].partition("-")[0].casefold()
        if not prefix:
            raise ValueError("Empty video prefix")
        options[prefix].setdefault((v, w), r)
    blocks = defaultdict(list)
    for prefix in sorted(options, key=lambda p: hashlib.sha256(p.encode()).digest()):
        blocks[tuple(sorted(options[prefix]))].append(options[prefix])
    return blocks


def _allocate(native, candidates, old_selection):
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    density = Counter(map(_coarse, native))
    cap = tuple(map(max, zip(*density)))
    weather = Counter(map(_weather, old_selection))
    previous = _wet_counts(old_selection)
    # Cover half the rain and snow frames (rounded up), preserving counterexamples.
    coverage = {w: (weather[w] + 1) // 2 for w in WET}
    if any(not previous[w][0] < coverage[w] < weather[w] for w in WET):
        raise ValueError("Baseline does not support the second wet-weather quota")
    blocks = _prefix_options(candidates, cap, weather)
    if sum(map(len, blocks.values())) < len(native):
        raise ValueError("Insufficient distinct video prefixes")

    # Integer units are frames, per option of a group of exchangeable prefixes.
    # Deficit variables count unpaired original coarse density signatures.
    columns = [(group, v, w) for group in sorted(blocks) for v, w in group]
    n = len(columns)
    kinds = sorted(density)
    bounds = [len(blocks[group]) for group, _, _ in columns] + [density[k] for k in kinds]
    rows, cols, values, lower, upper = [], [], [], [], []

    def constrain(pairs, low, high):
        for j, coefficient in pairs:
            if coefficient:
                rows.append(len(lower))
                cols.append(j)
                values.append(coefficient)
        lower.append(low)
        upper.append(high)

    groups = defaultdict(list)
    patterns = defaultdict(list)
    by_weather = defaultdict(list)
    profiles = []
    for j, (group, v, w) in enumerate(columns):
        groups[group].append(j)
        patterns[_coarse(v)].append(j)
        by_weather[w].append(j)
        profiles.append(_profile(v))
    for group, positions in groups.items():
        if len(positions) > 1:
            constrain(((i, 1) for i in positions), 0, len(blocks[group]))
    for j, goal in enumerate(_totals_v2(native)):
        constrain(((i, v[j]) for i, v in enumerate(profiles)), goal, goal)
    for w, count in sorted(weather.items()):
        slots = by_weather[w]
        constrain(((i, 1) for i in slots), count, count)
        if w in WET:
            constrain(((i, profiles[i][13]) for i in slots), coverage[w], coverage[w])
            constrain(((i, profiles[i][3] + profiles[i][4]) for i in slots),
                      previous[w][1] + 1, np.inf)
    for j, kind in enumerate(kinds):
        constrain([(i, 1) for i in patterns[kind]] + [(n + j, 1)], density[kind], np.inf)

    matrix = coo_matrix((values, (rows, cols)), shape=(len(lower), len(bounds))).tocsc()
    # One fewer density mismatch always dominates all possible wet-frame tie breaks.
    scale = sum(coverage.values()) + 1
    costs = [-int(w in WET and v[3] > 0) for _, v, w in columns] + [scale] * len(kinds)
    solution = milp(costs, integrality=np.ones(len(bounds)), bounds=Bounds(0, bounds),
                    constraints=LinearConstraint(matrix, lower, upper),
                    options={"time_limit": 120, "mip_rel_gap": 0.0})
    if not solution.success:
        raise ValueError(f"Cannot certify v2 allocation (status {solution.status}): {solution.message}")
    chosen = []
    for group, positions in groups.items():
        start = 0
        for j in positions:
            value = solution.x[j]
            quantity = round(float(value))
            end = start + quantity
            if quantity < 0 or end > len(blocks[group]) or abs(value - quantity) > 1.e-6:
                raise ValueError("Invalid integer allocation or prefix capacity")
            _, v, w = columns[j]
            chosen.extend(opt[v, w] for opt in blocks[group][start:end])
            start = end

    measured = [_donor(row) for row in chosen]
    wet = _wet_counts(chosen)
    common = sum((density & Counter(map(_coarse, measured))).values())
    objective = scale * (len(native) - common) - sum(v[2] for v in wet.values())
    if (len(chosen) != len(native) or _totals_v2(measured) != _totals_v2(native)
            or Counter(map(_weather, chosen)) != weather
            or len({r["clip_id"].partition("-")[0].casefold() for r in chosen}) != len(native)
            or any(wet[w][0] != coverage[w] or wet[w][1] <= previous[w][1] for w in WET)
            or abs(solution.fun - objective) > 1.e-6):
        raise ValueError("Second mix no longer satisfies the requested quotas")
    return sorted(chosen, key=lambda r: r["image"]), {
        "weather_actual": dict(weather), "same_density_count": common,
        "eligible_prefixes": sum(map(len, blocks.values())),
        "wet_fields": ["tiny_person_images", "tiny_person_boxes", "person_lt64_images"],
        "wet_v1": previous, "wet_v2": wet, "objective": objective,
    }


def build_night_mix_v2(project_manifest: Path, bdd_root: Path, intake_receipt: Path,
                       baseline_receipt: Path, baseline_sha256: str):
    """Bind the new plan to the first accepted plan and the matching, approved input pool."""
    receipt = _checked_json(baseline_receipt, baseline_sha256)
    original = baseline_receipt.parent / "plan.json"
    baseline = _checked_json(original, receipt["checksums"]["plan.json"])
    if (baseline["schema"] != "night_mix_v1" or baseline["purpose"] != "local_noncommercial_research"
            or baseline["deployment"] is not False or baseline["trainer_ready"] is not False
            or baseline["extra_supervised_classes"] != list(range(8))
            or baseline["extra_allow_obstacle_negative"] is not False):
        raise ValueError("Invalid v1 plan contract")
    intake = _checked_json(intake_receipt, baseline["receipt_sha256"])
    if (intake["restricted_research_copy"] is not True or intake["deployment"] is not False
            or intake["checksums"]["index.json"] != baseline["index_sha256"]):
        raise ValueError("Intake identity mismatch")
    index = _checked_json(intake_receipt.parent / "index.json", baseline["index_sha256"])
    project = _checked_json(project_manifest, baseline["project_manifest_sha256"])
    training = index["pools"]["candidate_only"]
    reserved = index["pools"]["external_holdout"]
    if (project["joint_supervision"] is not True or project["known_class_count"] != 8
            or index["dataset"] != "bdd100k/det_20" or index["schema_version"] != 1
            or index["project_manifest_sha256"] != baseline["project_manifest_sha256"]
            or [d["name"] for d in project["classes"]] != list(CLASS_NAMES)
            or index["classes"] != list(CLASS_NAMES) or index["deployment"] is not False
            or index["supervised_classes"] != list(range(8)) or index["scored_classes"] != [0, 5]
            or training["source_split"] != "train" or reserved["source_split"] != "val"):
        raise ValueError("Source or supervision contract changed")
    base = [r for r in project["images"] if r["split"] == "train"]
    anchors = [r for r in base if r["dataset"] == "acdc" and r["condition"] == "night"]
    expected = [(r["image"], r["sha256"]) for r in baseline["extra_acdc_replay"]]
    native = [_anchor(r) for r in anchors]
    if (not native or sorted((r["image"], r["sha256"]) for r in anchors) != sorted(expected)
            or any(not r["image"].startswith("images/train/acdc/night/")
                   or r["supervised_classes"] != list(range(8)) or r["roi_mask"] is not None for r in anchors)
            or _totals(list(map(_coarse, native))) != baseline["extra_exposure"]
            or len(base) != baseline["base_train_size"]
            or Counter(r["dataset"] for r in base) != baseline["base_train_by_source"]
            or len(base) + len(anchors) != baseline["samples_per_arm"]):
        raise ValueError("Replay inputs changed since v1")

    # Only identity fields are needed from the external holdout, never pixels or counts.
    clips = {r["clip_id"].casefold() for r in reserved["frames"]}
    hashes = {r["sha256"] for r in reserved["frames"]} | {r["sha256"] for r in project["images"]}
    pixels = {r["rgb_sha256"] for r in reserved["frames"]}
    names = {PurePosixPath(r["image"]).name.casefold() for r in reserved["frames"]}
    candidates = {}
    for r in training["frames"]:
        name = r["image"]
        key = r["clip_id"].casefold()
        if (r["timeofday"] != "night" or not re.fullmatch(r"images/100k/train/[\w-]+\.jpg", name)
                or PurePosixPath(name).name.casefold() in names or not key or key in clips
                or r["sha256"] in hashes
                or r["rgb_sha256"] in pixels):
            raise ValueError("Invalid or overlapping training candidate")
        names.add(PurePosixPath(name).name.casefold())
        clips.add(key)
        hashes.add(r["sha256"])
        pixels.add(r["rgb_sha256"])
        candidates[name] = r
    old = []
    for ref in baseline["extra_bdd_train"]:
        row = candidates.get(ref["image"])
        if not row or any(row[k] != ref[k] for k in ("sha256", "clip_id")):
            raise ValueError("First plan and candidate pool disagree")
        old.append(row)
    if (len({r["clip_id"].partition("-")[0].casefold() for r in old}) != len(native)
            or _totals([_external(r) for r in old]) != baseline["extra_exposure"]
            or Counter(map(_weather, old)) != baseline["balance"]["weather_actual"]):
        raise ValueError("First plan has inconsistent exposure")
    selected, balance = _allocate(native, candidates.values(), old)
    for r in anchors:
        _check_image(project_manifest.resolve().parent, r)
    for r in selected:
        _check_image(bdd_root.resolve(strict=True), r)
    if _sha(original) != receipt["checksums"]["plan.json"] or _sha(baseline_receipt) != baseline_sha256:
        raise ValueError("First plan changed during allocation")
    # Retain the replay list, identity and supervision fields of the first plan.
    return {
        **baseline, "schema": "night_mix_v2", "baseline_receipt_sha256": baseline_sha256,
        "baseline_plan_sha256": receipt["checksums"]["plan.json"], "balance": balance,
        "fine_fields": list(FIELDS), "replay_counts": list(_totals_v2(native)[:12]),
        "v1_counts": list(_totals_v2(list(map(_donor, old)))[:12]),
        "v2_counts": list(_totals_v2(list(map(_donor, selected)))[:12]),
        "extra_bdd_train": [{k: r[k] for k in ("image", "sha256", "clip_id")} for r in selected],
    }
