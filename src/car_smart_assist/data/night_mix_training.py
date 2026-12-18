"""Bind a verified, local v2 night plan to one joint training arm only."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re

from car_smart_assist.data.bdd_night import CLASS_NAMES
from car_smart_assist.data.night_batching import BatchProfiles, batch_profiles
from car_smart_assist.data.night_mix import _checked_json, _check_image, _sha, _totals
from car_smart_assist.data.night_mix_v2 import _anchor, _coarse, _donor, _totals_v2


@dataclass(frozen=True)
class NightFrame:
    path: Path
    sha256: str
    # None means replay the original training label. () means an external negative.
    boxes: tuple[tuple[float, ...], ...] | None


@dataclass(frozen=True)
class NightMix:
    arm: str
    receipt_sha256: str
    manifest_sha256: str
    index_path: Path
    base_size: int
    frames: tuple[NightFrame, ...]
    pairing: BatchProfiles | None = None
    obstacle_normalization: str | None = None

    @property
    def identity(self):
        size = None if self.pairing is None else self.pairing.batch_size
        return _identity(self.arm, self.receipt_sha256, size, self.obstacle_normalization)


def _identity(arm, receipt_hash, size=None, normalization=None):
    result = {"adapter": 1, "arm": arm, "receipt_sha256": receipt_hash,
              "extra_obstacle_supervision": False}
    if size is not None:
        result["batching"] = {"mode": "paired_v1", "batch_size": size}
    if normalization is not None:
        result["obstacle_normalization"] = normalization
    return result


def night_mix_identity(cfg):
    """Absent is the only default. Reject partial, misspelled or ambiguous opt-ins."""
    if "obstacle_normalization" in cfg:
        raise ValueError("Place obstacle_normalization under night_mix_v2")
    if "night_mix_v2" not in cfg:
        return None
    options = cfg["night_mix_v2"]
    required = {"arm", "receipt", "receipt_sha256", "intake"}
    if (not isinstance(options, dict) or set(options) - {"batching", "obstacle_normalization"} != required
            or any(not isinstance(v, str) or not v.strip() for v in options.values())
            or options["arm"] not in ("replay", "external")
            or not re.fullmatch("[0-9a-f]{64}", options["receipt_sha256"])):
        raise ValueError("night_mix_v2 requires arm (replay/external), receipt, receipt_sha256 and intake")
    if cfg.get("night_grid_alignment", False) or cfg.get("train", {}).get("rect", False):
        raise ValueError("Night mix requires fixed, non-rectangular training without grid shifts")
    size = None
    if "batching" in options:
        size = cfg.get("train", {}).get("batch")
        if (options["batching"] != "paired_v1" or options["arm"] != "external"
                or type(size) is not int or size < 1):
            raise ValueError("paired_v1 requires the external arm and a positive batch size")
    normalization = options.get("obstacle_normalization")
    if normalization is not None:
        from car_smart_assist.perception.obstacle_normalization import MODES

        if normalization not in MODES:
            raise ValueError("Invalid night_mix_v2 obstacle_normalization")
    return _identity(options["arm"], options["receipt_sha256"], size, normalization)


def _external_frames(index, plan, project, image_root):
    training = index["pools"]["candidate_only"]
    holdout = index["pools"]["external_holdout"]
    if (index["dataset"] != "bdd100k/det_20" or index["schema_version"] != 1
            or training["source_split"] != "train" or holdout["source_split"] != "val"
            or index["deployment"] is not False or index["classes"] != list(CLASS_NAMES)
            or index["supervised_classes"] != list(range(8))
            or index["project_manifest_sha256"] != plan["project_manifest_sha256"]):
        raise ValueError("Unexpected external intake contract")
    pool = {r["image"]: r for r in training["frames"]}
    if len(pool) != len(training["frames"]):
        raise ValueError("Duplicate candidate paths")
    forbidden = holdout["frames"]
    hashes = {r["sha256"] for r in project["images"]} | {r["sha256"] for r in forbidden}
    pixels = {r["rgb_sha256"] for r in forbidden}
    clips = {r["clip_id"].casefold() for r in forbidden}
    names = {PurePosixPath(r["image"]).name.casefold() for r in forbidden}
    prefixes = set()
    selected = []
    for ref in plan["extra_bdd_train"]:
        name = ref["image"]
        r = pool.get(name)
        if (not r or not re.fullmatch(r"images/100k/train/[A-Za-z0-9_-]+\.jpg", name)
                or r["timeofday"] != "night" or r["clip_id"] != ref["clip_id"]
                or r["sha256"] != ref["sha256"]):
            raise ValueError("Night plan references an invalid or non-training image")
        clip = r["clip_id"].casefold()
        prefix = clip.partition("-")[0]
        basename = PurePosixPath(name).name.casefold()
        if (not prefix or prefix in prefixes or clip in clips or basename in names
                or r["sha256"] in hashes or r["rgb_sha256"] in pixels):
            raise ValueError("Duplicate or reserved night image")
        prefixes.add(prefix)
        clips.add(clip)
        names.add(basename)
        hashes.add(r["sha256"])
        pixels.add(r["rgb_sha256"])
        _check_image(image_root, r)
        selected.append(r)
    return selected


def _normalized(frame):
    # Endpoints in the accepted index already use half-open coordinates.
    for t in frame["targets"]:
        l, top, r, bottom = t["box"]
        yield (t["class_id"], (l+r)/2560, (top+bottom)/1440, (r-l)/1280, (bottom-top)/720)


def load_night_mix(root, cfg, manifest) -> NightMix:
    """Preflight before loading a checkpoint or archiving any existing training state."""
    identity = night_mix_identity(cfg)
    if identity is None or not manifest.get("joint_supervision"):
        raise ValueError("Night mix requires explicit joint supervision")
    opts = cfg["night_mix_v2"]
    receipt = (root / opts["receipt"]).resolve(strict=True)
    index_receipt = (root / opts["intake"]).resolve(strict=True)
    accepted = _checked_json(receipt, identity["receipt_sha256"])
    plan = _checked_json(receipt.parent / "plan.json", accepted["checksums"]["plan.json"])
    comparison = _checked_json(receipt.parent / "comparison.json", accepted["checksums"]["comparison.json"])
    if (plan["schema"] != "night_mix_v2" or plan["purpose"] != "local_noncommercial_research"
            or plan["deployment"] is not False or accepted["publication"] is not False
            or plan["baseline_plan_sha256"] != accepted["baseline_plan_sha256"]
            or plan["baseline_receipt_sha256"] != accepted["baseline_receipt_sha256"]
            or plan["extra_allow_obstacle_negative"] is not False
            or plan["extra_supervised_classes"] != list(range(8))
            or manifest["known_class_count"] != 8
            or [r["name"] for r in manifest["classes"]] != list(CLASS_NAMES)):
        raise ValueError("Night plan is incompatible with joint traffic supervision")
    project = (root / cfg["data"]).resolve().parent
    if _sha(project / "manifest.json") != plan["project_manifest_sha256"]:
        raise ValueError("Night plan belongs to another joint manifest")
    intake = _checked_json(index_receipt, plan["receipt_sha256"])
    index_path = index_receipt.parent / "index.json"
    if (intake["restricted_research_copy"] is not True or intake["deployment"] is not False
            or intake["checksums"]["index.json"] != plan["index_sha256"]):
        raise ValueError("Unexpected intake receipt")
    base = [r for r in manifest["images"] if r["split"] == "train"]
    replay = {r["image"]: r for r in base if r["dataset"] == "acdc" and r["condition"] == "night"}
    refs = plan["extra_acdc_replay"]
    if (not refs or len(base) != plan["base_train_size"]
            or len(refs) != len(plan["extra_bdd_train"]) or len(base) + len(refs) != plan["samples_per_arm"]
            or sorted(replay) != sorted(r["image"] for r in refs)):
        raise ValueError("Night plan does not preserve the original training exposures")
    native = []
    for ref in refs:
        r = replay[ref["image"]]
        if (r["sha256"] != ref["sha256"] or not ref["image"].startswith("images/train/acdc/night/")
                or r["supervised_classes"] != list(range(8)) or r["roi_mask"] is not None):
            raise ValueError("Invalid ACDC replay image or supervision")
        _check_image(project, r)
        native.append(_anchor(r))
    totals = list(_totals_v2(native)[:12])
    if (not totals == comparison["replay"] == comparison["second"] == plan["replay_counts"] == plan["v2_counts"]
            or not _totals(list(map(_coarse, native))) == plan["extra_exposure"] == comparison["original_quotas"]):
        raise ValueError("Night mix quotas do not match the accepted comparison")
    pairing = None
    if identity["arm"] == "replay":
        frames = tuple(NightFrame(project / r["image"], r["sha256"], None) for r in refs)
    else:
        bdd = (root / "data/external/bdd100k").resolve(strict=True)
        index = _checked_json(index_path, plan["index_sha256"])
        selected = _external_frames(index, plan, manifest, bdd)
        # _donor validates all eight classes and bounds, including non-target traffic labels.
        if _totals_v2(list(map(_donor, selected))) != _totals_v2(native):
            raise ValueError("Selected training annotations no longer match replay exposure")
        frames = tuple(NightFrame(bdd / r["image"], r["sha256"], tuple(_normalized(r)))
                       for r in selected)
        if "batching" in identity:
            pairing = batch_profiles((replay[r["image"]] for r in refs), selected,
                                     identity["batching"]["batch_size"])
    return NightMix(identity["arm"], identity["receipt_sha256"], plan["project_manifest_sha256"],
                    index_path, len(base), frames, pairing, identity.get("obstacle_normalization"))
