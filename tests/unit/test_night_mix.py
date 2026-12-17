"""Small independent fixtures for paired night exposure and source isolation."""
import hashlib
import json

import pytest

from car_smart_assist.data.night_mix import build_night_mix


def dump(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = json.dumps(data).encode("utf8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def setup_pair(tmp_path, change=None):
    project = tmp_path / "project/manifest.json"
    root = tmp_path / "outside"
    intake = tmp_path / "receipts"
    names = "car truck bus motorcycle bicycle person rider train road_obstacle".split()

    def source(base, image):
        path = base / image
        path.parent.mkdir(exist_ok=True, parents=True)
        raw = image.encode()
        path.write_bytes(raw)
        return dict(image=image, sha256=hashlib.sha256(raw).hexdigest())

    # Native 1920 x 1080 boxes of 16 x 16 and 32 x 32 become 8 x 8 and 16 x 16.
    def native(cls, width):
        return [cls, 0.5, 0.5, width / 1920, width / 1080]

    def candidate(key, objects):
        return dict(source(root, f"images/100k/train/{key}.jpg"), timeofday="night",
                    weather="clear", rgb_sha256="rgb" + key, clip_id=key,
                    targets=[dict(class_id=c, box=[0, 0, size, size]) for c, size in objects])

    anchor = []
    for i, objects in enumerate(([native(0, 16), native(5, 32)], [native(0, 32), native(5, 16)], [])):
        anchor.append(dict(source(project.parent, f"images/train/acdc/night/{i}.png"), split="train",
                           condition="night", dataset="acdc", supervised_classes=list(range(8)),
                           roi_mask=None, boxes=objects))
    anchor += [dict(split="train", dataset="lost_and_found", sha256="obstacle"),
               dict(split="val", dataset="acdc", condition="night", sha256="oldval")]
    joint = dict(images=anchor, classes=[{"name": n} for n in names],
                 joint_supervision=True, known_class_count=8)
    # External 1280 x 720 with edges 20 and 24 becomes 15 and 18 at reference size.
    rows = [candidate("a-1", [(0, 20), (5, 24)]), candidate("b-2", [(0, 24), (5, 20)]),
            candidate("c-3", []), candidate("d-4", [(0, 24), (0, 24)])]
    frozen = dict(clip_id="holdout", sha256="outside_val", rgb_sha256="outside_rgb")
    if change:
        change(rows, frozen)
    data = dict(dataset="bdd100k/det_20", schema_version=1, classes=names, deployment=False,
                supervised_classes=list(range(8)), scored_classes=[0, 5],
                project_manifest_sha256=dump(project, joint),
                pools={"candidate_only": dict(source_split="train", frames=rows),
                       "external_holdout": dict(source_split="val", frames=[frozen])})
    receipt = intake / "accepted.json"
    expected = dump(receipt, dict(deployment=False, restricted_research_copy=True,
                                  checksums={"index.json": dump(intake / "index.json", data)}))
    return project, root, receipt, expected


def test_pair_preserves_sizes_and_repeats_only_training(tmp_path):
    inputs = setup_pair(tmp_path)
    plan = build_night_mix(*inputs)
    assert plan["base_train_by_source"] == {"acdc": 3, "lost_and_found": 1}
    assert plan["samples_per_arm"] == 7
    assert plan["extra_exposure"] == [3, 1, 1, 1, 1, 2, 1, 1]
    assert len(plan["extra_acdc_replay"]) == 3
    assert [r["clip_id"] for r in plan["extra_bdd_train"]] == ["a-1", "b-2", "c-3"]
    assert plan["balance"]["same_density_count"] == 3
    assert plan["balance"]["weather_actual"] == {"clear": 3}
    assert not plan["trainer_ready"] and not plan["deployment"]
    assert not plan["extra_allow_obstacle_negative"] and plan["extra_supervised_classes"] == list(range(8))


@pytest.mark.parametrize("field", ["clip_id", "sha256", "rgb_sha256"])
def test_holdout_collision_aborts_even_for_unselected_image(tmp_path, field):
    def change(rows, reserved):
        reserved[field] = rows[-1][field]

    with pytest.raises(ValueError, match="overlapping"):
        build_night_mix(*setup_pair(tmp_path, change))


@pytest.mark.parametrize("bad", ["day", "path", "project", "class", "prefix", "size"])
def test_never_downgrade_exposure_or_use_invalid_donors(tmp_path, bad):
    def change(rows, reserved):
        if bad == "day":
            rows[0]["timeofday"] = "daytime"
        elif bad == "path":
            rows[0]["image"] = "images/100k/val/a-1.jpg"
        elif bad == "project":
            rows[0]["sha256"] = "oldval"
        elif bad == "class":
            rows[0]["targets"][0]["class_id"] = 8
        elif bad == "prefix":
            rows[1]["clip_id"] = "a-2"
        else:
            # No tiny person remains, even though the main class totals could still match.
            rows[1]["targets"][1]["box"] = [0, 0, 24, 24]

    inputs = setup_pair(tmp_path, change)
    with pytest.raises(ValueError, match="overlapping|traffic target|prefixes|could not be certified"):
        build_night_mix(*inputs)


@pytest.mark.parametrize("asset", ["receipt", "index", "manifest", "new_image", "old_image"])
def test_stale_inputs_are_rejected(tmp_path, asset):
    project, root, receipt, expected = setup_pair(tmp_path)
    path = {"receipt": receipt, "index": receipt.parent / "index.json", "manifest": project,
            "new_image": root / "images/100k/train/a-1.jpg",
            "old_image": project.parent / "images/train/acdc/night/0.png"}[asset]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed input|or changed"):
        build_night_mix(project, root, receipt, expected)
