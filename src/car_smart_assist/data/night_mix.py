"""Plan a source-only, whole-frame night-data comparison. Never alter joint manifests."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from car_smart_assist.data.bdd_night import CLASS_NAMES


def _sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _signature(boxes):
    """Counts at reference long side 960: car tiny/other, person tiny/other."""
    counts = [0] * 4
    for cls, area in boxes:
        if cls in (0, 5):
            counts[2 * (cls == 5) + (area >= 256)] += 1
    return tuple(counts)


def _native(row):
    return _signature((c, w * 960 * h * 540) for c, _, _, w, h in row["boxes"])


def _external(row):
    def targets():
        for t in row["targets"]:
            x1, y1, x2, y2 = t["box"]
            if (type(t["class_id"]) is not int or t["class_id"] not in range(8)
                    or not (0 <= x1 < x2 <= 1280 and 0 <= y1 < y2 <= 720)):
                raise ValueError("Invalid BDD traffic target")
            yield t["class_id"], (x2 - x1) * (y2 - y1) * 9 / 16

    return _signature(targets())


def _exposure(counts):
    return (1, *counts, int(sum(counts[2:]) > 0), int(counts[2] > 0), int(not any(counts)))


def _totals(signatures):
    return [sum(column) for column in zip(*map(_exposure, signatures))]


def _weather_quota(rows, n):
    counts = Counter(row["weather"] or "undefined" for row in rows)
    whole = {w: n * k // len(rows) for w, k in counts.items()}
    order = sorted(counts, key=lambda w: (-(n * counts[w] % len(rows)), w))
    for w in order[:n - sum(whole.values())]:
        whole[w] += 1
    return dict(sorted(whole.items()))


def _select(native, candidates):
    """One image per prefix. Match aggregate exposure exactly, then density and weather."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    if not native or not candidates:
        raise ValueError("Both night pools must be nonempty")
    cap = tuple(map(max, zip(*native)))
    original = Counter(native)
    quota = _weather_quota(candidates, len(native))
    cells = defaultdict(list)
    prefixes = set()
    # The prefix is a conservative diversity cap, not evidence of different roads.
    for row in sorted(candidates, key=lambda r: hashlib.sha256(r["image"].encode()).digest()):
        sig = _external(row)
        prefix = row["clip_id"].split("-", 1)[0].casefold()
        if prefix in prefixes or any(x > m for x, m in zip(sig, cap)):
            continue
        prefixes.add(prefix)
        cells[sig, row["weather"] or "undefined"].append(row)

    if len(prefixes) < len(native):
        raise ValueError("Insufficient distinct candidate prefixes")
    keys = sorted(cells)
    n = len(keys)
    # Each column takes a bounded integer number of frames from one cell.
    hard = np.asarray([_exposure(sig) for sig, _ in keys], dtype=float).T
    target = np.asarray(_totals(native), dtype=float)
    kinds = sorted(original)
    soft = np.asarray([[sig == kind for sig, _ in keys] for kind in kinds]
                      + [[weather == w for _, weather in keys] for w in quota], dtype=float)
    ideal = np.asarray([original[k] for k in kinds] + list(quota.values()), dtype=float)
    # One unit of shortfall costs one frame in either distribution. The two totals are fixed.
    m = len(ideal)
    matrix = np.block([[hard, np.zeros((len(target), m))], [soft, np.eye(m)]])
    bounds = Bounds(0, np.r_[[len(cells[key]) for key in keys], ideal])
    limits = LinearConstraint(matrix, np.r_[target, ideal], np.r_[target, np.full(m, np.inf)])
    result = milp(np.r_[np.zeros(n), np.ones(m)], integrality=np.r_[np.ones(n), np.zeros(m)],
                  bounds=bounds, constraints=limits, options={"time_limit": 120, "mip_rel_gap": 0.0})
    if not result.success:
        raise ValueError(f"Night mix could not be certified. Solver status {result.status}: {result.message}")
    chosen = []
    for key, amount in zip(keys, result.x[:n], strict=True):
        count = round(float(amount))
        if not 0 <= count <= len(cells[key]) or abs(amount - count) > 1e-6:
            raise ValueError("Invalid integer allocation")
        chosen.extend(cells[key][:count])
    actual = Counter(_external(row) for row in chosen)
    if _totals(list(actual.elements())) != target.tolist():
        raise ValueError("Source comparison changed target exposure")
    weather = Counter(row["weather"] or "undefined" for row in chosen)
    return sorted(chosen, key=lambda r: r["image"]), {
        "weather_target": quota, "weather_actual": dict(weather),
        "same_density_count": sum((actual & original).values()),
        "eligible_prefixes": len(prefixes),
    }


def _checked_json(path, expected):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Changed input: {path.name}")
    return json.loads(payload)


def _check_image(root, row):
    file = root / row["image"]
    if not file.is_relative_to(root) or file.resolve(strict=True) != file or _sha(file) != row["sha256"]:
        raise ValueError("Source image outside the approved root or changed")


def build_night_mix(project_manifest: Path, bdd_root: Path, receipt: Path, receipt_sha256: str):
    """Return a sampling plan only. A downstream trainer must explicitly support its supervision."""
    verified = _checked_json(receipt, receipt_sha256)
    if (verified.get("restricted_research_copy") is not True
            or verified.get("deployment") is not False):
        raise ValueError("Expected a research-only intake receipt")
    signature = verified["checksums"]["index.json"]
    index = _checked_json(receipt.parent / "index.json", signature)
    joint = _checked_json(project_manifest, index["project_manifest_sha256"])
    if (not joint["joint_supervision"] or joint["known_class_count"] != 8
            or [r["name"] for r in joint["classes"]] != list(CLASS_NAMES)
            or index["dataset"] != "bdd100k/det_20" or index["schema_version"] != 1
            or index["classes"] != list(CLASS_NAMES) or index["deployment"] is not False
            or index["supervised_classes"] != list(range(8)) or index["scored_classes"] != [0, 5]):
        raise ValueError("Unexpected training sources or class contract")
    train = [r for r in joint["images"] if r["split"] == "train"]
    anchor = [r for r in train if r["dataset"] == "acdc" and r["condition"] == "night"]
    if (len({r["image"] for r in anchor}) != len(anchor)
            or any(not r["image"].startswith("images/train/acdc/night/")
                   or r["supervised_classes"] != list(range(8)) or r["roi_mask"] is not None
                   for r in anchor)):
        raise ValueError("ACDC night supervision changed")
    a = index["pools"]["candidate_only"]
    b = index["pools"]["external_holdout"]
    if a["source_split"] != "train" or b["source_split"] != "val":
        raise ValueError("External source roles changed")
    # Only identities from the holdout are used for the leakage guard. Never read its pixels.
    clips = {r["clip_id"].casefold() for r in b["frames"]}
    pixels = {r["rgb_sha256"] for r in b["frames"]}
    hashes = {r["sha256"] for r in joint["images"]} | {r["sha256"] for r in b["frames"]}
    candidates = a["frames"]
    for r in candidates:
        cid = r["clip_id"].casefold()
        if (r["timeofday"] != "night" or not re.fullmatch(r"images/100k/train/[\w-]+\.jpg", r["image"])
                or not cid or cid in clips or r["rgb_sha256"] in pixels or r["sha256"] in hashes):
            raise ValueError("Invalid or overlapping external candidate")
        clips.add(cid)
        pixels.add(r["rgb_sha256"])
        hashes.add(r["sha256"])
    signatures = [_native(row) for row in anchor]
    selected, balance = _select(signatures, candidates)
    for row in anchor:
        _check_image(project_manifest.resolve().parent, row)
    for row in selected:
        _check_image(bdd_root.resolve(strict=True), row)

    def reference(r):
        return {"image": r["image"], "sha256": r["sha256"]}

    return {
        "schema": "night_mix_v1", "purpose": "local_noncommercial_research",
        "deployment": False, "trainer_ready": False, "project_manifest_sha256": index["project_manifest_sha256"],
        "index_sha256": signature, "receipt_sha256": receipt_sha256,
        "base_train_by_source": dict(Counter(r["dataset"] for r in train)),
        "base_train_size": len(train), "samples_per_arm": len(train) + len(anchor),
        "extra_supervised_classes": list(range(8)), "extra_allow_obstacle_negative": False,
        "exposure_fields": ["images", "tiny_car", "other_car", "tiny_person", "other_person",
                            "person_images", "tiny_person_images", "neither_images"],
        "extra_exposure": _totals(signatures), "balance": balance,
        "extra_acdc_replay": [reference(r) for r in sorted(anchor, key=lambda r: r["image"])],
        "extra_bdd_train": [dict(reference(r), clip_id=r["clip_id"]) for r in selected],
    }
