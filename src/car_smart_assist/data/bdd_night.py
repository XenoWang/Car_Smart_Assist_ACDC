"""Read licensed BDD100K Detection 2020 keyframes without changing existing YOLO splits."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from PIL import Image

# External audit only. Preserve the project's order, including the unsupervised last class.
CLASS_NAMES = ("car", "truck", "bus", "motorcycle", "bicycle", "person", "rider", "train", "road_obstacle")
MAPPING = {name: name for name in CLASS_NAMES[:8]}
MAPPING.update(pedestrian="person", bike="bicycle", motor="motorcycle", caravan="car", van="car")
WIDTH, HEIGHT = 1280, 720
SPLITS = {"train": "candidate_only", "val": "external_holdout"}
_FILENAME = re.compile(r"[A-Za-z0-9_-]+\.jpg", re.ASCII)
_CLIP = re.compile(r"[A-Za-z0-9_-]+", re.ASCII)
_TIMES = {"daytime", "dawn/dusk", "night", "undefined"}


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _unique(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"Duplicate annotation key: {key}")
        obj[key] = value
    return obj


def _frames(path: Path) -> Iterable[dict]:
    """Read a Scalabel JSON array incrementally. Reject partial and concatenated documents."""
    decoder = json.JSONDecoder(object_pairs_hook=_unique)
    with path.open("r", encoding="utf-8-sig") as fp:
        buf = ""
        eof = False

        def refill():
            nonlocal buf, eof
            more = fp.read(1 << 18)
            buf += more
            eof = not more

        def ready():
            nonlocal buf
            buf = buf.lstrip()
            while not buf and not eof:
                refill()
                buf = buf.lstrip()
            return buf[:1]

        if ready() != "[":
            raise ValueError(f"Expected a frame array in {path.name}")
        buf = buf[1:]
        first = True
        while ready() != "]":
            if not first:
                if ready() != ",":
                    raise ValueError(f"Expected a frame separator in {path.name}")
                buf = buf[1:]
            if ready() != "{":
                raise ValueError(f"Invalid frame or truncated array in {path.name}")
            while True:
                try:
                    entry, end = decoder.raw_decode(buf)
                    break
                except json.JSONDecodeError:
                    if eof or len(buf) > 16 * 1024 * 1024:
                        raise ValueError(f"Invalid frame in {path.name}") from None
                    refill()
            first = False
            buf = buf[end:]
            yield entry
        buf = buf[1:]
        if ready():
            raise ValueError(f"Trailing data in {path.name}")


def _local(root: Path, *parts: str) -> Path:
    path = root.joinpath(*parts).resolve(strict=True)
    if path != root.joinpath(*parts) or not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Dataset member outside the local source")
    return path


def _name(frame: dict) -> str:
    name = frame.get("name")
    if not isinstance(name, str) or _FILENAME.fullmatch(name) is None:
        raise ValueError("Expected a single keyframe JPEG name")
    return name


def _attributes(frame: dict) -> dict:
    value = frame.get("attributes")
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("Expected frame attributes")
    for key in ("timeofday", "weather", "scene"):
        if value.get(key) is not None and not isinstance(value[key], str):
            raise ValueError(f"Invalid frame attribute {key}")
    if value.get("timeofday") is not None and value["timeofday"] not in _TIMES:
        raise ValueError("Unknown time of day")
    return value


def _labels(frame: dict):
    labels = frame.get("labels")
    if not isinstance(labels, list):
        return [], "missing_labels"
    output = []
    for label in labels:
        if not isinstance(label, dict) or not isinstance(label.get("category"), str):
            raise ValueError("Malformed detection label")
        attr = label.get("attributes")
        if attr is None:
            attr = {}
        if not isinstance(attr, dict):
            raise ValueError("Malformed label attributes")
        for flags in (label, attr):
            for flag in ("crowd", "iscrowd", "ignored", "ignore"):
                enabled = flags.get(flag, False)
                if type(enabled) not in (bool, int) or enabled not in (0, 1):
                    raise ValueError(f"Invalid flag {flag}")
                if enabled:
                    return [], "crowd_or_ignore"
        category = label["category"]
        if category in ("traffic light", "traffic sign"):
            continue
        if category in ("other person", "other vehicle", "trailer"):
            return [], "ambiguous_class"
        if category not in MAPPING:
            return [], "unknown_class"
        rect = label.get("box2d")
        if not isinstance(rect, dict):
            return [], "missing_box"
        xyxy = [rect.get(k) for k in ("x1", "y1", "x2", "y2")]
        if any(type(v) not in (float, int) or not math.isfinite(v) for v in xyxy):
            raise ValueError("Non-finite or nonnumeric box coordinate")
        l, t, r, b = xyxy
        if not (0 <= l <= r <= WIDTH and l < WIDTH and 0 <= t <= b <= HEIGHT and t < HEIGHT):
            raise ValueError("Detection box outside the 1280 by 720 image")
        # Scalabel box2d's right/bottom endpoints are inclusive. Convert once to half-open edges.
        box = [l, t, min(r + 1, WIDTH), min(b + 1, HEIGHT)]
        output.append({"class_id": CLASS_NAMES.index(MAPPING[category]), "box": box,
                       "source_category": category, "source_id": label.get("id")})
    return output, None


def night_manifest(root: Path, project_manifest: Path, attributes_dir: Path | None = None) -> dict:
    """Index train and val separately. Never enumerate the external test partition."""
    root = root.resolve(strict=True)
    signature = _sha(project_manifest)
    existing = json.loads(project_manifest.read_bytes())
    if [c["name"] for c in existing["classes"]] != list(CLASS_NAMES):
        raise ValueError("Project class order changed")
    known_hashes = {row["sha256"] for row in existing["images"]}
    seen_ids, seen_clips, source_hashes = set(), {}, {}
    seen_rgb, seen_files = set(), set()
    pools = {}
    for split, role in SPLITS.items():
        path = _local(root, "labels", "det_20", f"det_{split}.json")
        source_hashes[path.name] = _sha(path)
        supplementary = {}
        if attributes_dir is not None:
            aux = _local(attributes_dir.resolve(strict=True), f"bdd100k_labels_images_{split}.json")
            source_hashes[aux.name] = _sha(aux)
            for frame in _frames(aux):
                name = _name(frame)
                if name in supplementary:
                    raise ValueError("Duplicate frame attributes")
                supplementary[name] = _attributes(frame)
            if _sha(aux) != source_hashes[aux.name]:
                raise ValueError("Metadata changed during import")

        items, deferred, counts = [], [], Counter()
        for frame in _frames(path):
            name = _name(frame)
            if name.casefold() in seen_ids:
                raise ValueError(f"Duplicate frame name: {name}")
            seen_ids.add(name.casefold())
            clip = frame.get("videoName")
            if clip is None or clip == "":
                clip = Path(name).stem
            if isinstance(clip, str) and clip.lower().endswith((".mov", ".mp4", ".jpg")):
                clip = Path(clip).stem if "/" not in clip and "\\" not in clip else clip
            if not isinstance(clip, str) or not _CLIP.fullmatch(clip):
                raise ValueError("Invalid video identifier")
            clip = clip.casefold()
            if seen_clips.setdefault(clip, split) != split:
                raise ValueError(f"Cross-split video: {clip}")
            primary = _attributes(frame)
            backup = supplementary.get(name, {})
            time = primary.get("timeofday")
            if time in (None, "undefined"):
                time = backup.get("timeofday")
            elif backup.get("timeofday") not in (None, "undefined", time):
                raise ValueError("Conflicting time-of-day metadata")
            counts["source_frames"] += 1
            if time != "night":
                counts["unresolved_time" if time in (None, "undefined") else "other_time"] += 1
                continue
            counts["night"] += 1
            boxes, reason = _labels(frame)
            if reason:
                deferred.append({"name": name, "reason": reason})
                continue
            image_path = _local(root, "images", "100k", split, name)
            raw = image_path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen_files or digest in known_hashes:
                raise ValueError(f"Duplicate image content: {name}")
            with Image.open(io.BytesIO(raw)) as image:
                if image.format != "JPEG" or image.size != (WIDTH, HEIGHT) or image.getexif().get(274, 1) != 1:
                    raise ValueError(f"Unexpected format, resolution or rotation: {name}")
                pixel_hash = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
            if pixel_hash in seen_rgb:
                raise ValueError(f"Duplicate decoded RGB: {name}")
            seen_files.add(digest)
            seen_rgb.add(pixel_hash)
            counts["accepted"] += 1
            counts["no_target"] += int(not any(t["class_id"] in (0, 5) for t in boxes))
            for t in boxes:
                counts[CLASS_NAMES[t["class_id"]]] += 1
            items.append(dict(image=image_path.relative_to(root).as_posix(), clip_id=clip,
                              sha256=digest, rgb_sha256=pixel_hash, targets=boxes,
                              clip_key_source="videoName" if frame.get("videoName") else "keyframe",
                              weather=primary.get("weather") or backup.get("weather"),
                              scene=primary.get("scene") or backup.get("scene"), timeofday=time))
        if not items:
            raise ValueError(f"No usable night frames in {split}. Check time-of-day metadata and labels.")
        if _sha(path) != source_hashes[path.name]:
            raise ValueError("Annotations changed during import")
        counts["deferred"] = len(deferred)
        counts["distinct_clips"] = len({item["clip_id"] for item in items})
        pools[role] = dict(source_split=split, counts=dict(counts), deferred=deferred,
                           frames=sorted(items, key=lambda item: item["image"]))
    if _sha(project_manifest) != signature:
        raise ValueError("Project manifest changed during import")
    return dict(dataset="bdd100k/det_20", schema_version=1, project_manifest_sha256=signature,
                source_labels=source_hashes, classes=list(CLASS_NAMES), scored_classes=[0, 5],
                supervised_classes=list(range(8)), deployment=False, pools=pools)
