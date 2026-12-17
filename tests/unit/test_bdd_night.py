"""Synthetic external-label cases. No licensed BDD100K files or project images are used."""
import hashlib
import importlib.util
import json
from pathlib import Path

from PIL import Image
import pytest

from car_smart_assist.data.bdd_night import _frames, night_manifest


def entry(name, labels, time="night", video=None):
    return {"name": name+".jpg", "videoName": video, "attributes": {"timeofday": time}, "labels": labels}


def label(category, xy=(12, 15, 19, 34), **flags):
    return {"category": category, "attributes": flags,
            "box2d": dict(zip(("x1", "y1", "x2", "y2"), xy))}


def fixture(tmp_path, train, val):
    root = tmp_path / "bdd"
    ref = tmp_path / "manifest.json"
    order = ["car", "truck", "bus", "motorcycle", "bicycle", "person", "rider", "train", "road_obstacle"]
    ref.write_text(json.dumps(dict(classes=[dict(name=s) for s in order], images=[])), encoding="utf8")
    folder = root / "labels/det_20"
    folder.mkdir(parents=True)
    for k, rows in (("train", train), ("val", val)):
        (folder / ("det_"+k+".json")).write_text(json.dumps(rows), encoding="utf8")
        (root / "images/100k" / k).mkdir(parents=True)
    return root, ref


def jpeg(root, split, key, gray):
    p = root / "images/100k" / split / (key+".jpg")
    Image.new("RGB", (1280, 720), (gray, gray, gray)).save(p)
    return p


def test_preserve_roles_coverage_negatives_and_endpoints(tmp_path):
    train = [
        entry("keep", [label("car"), label("rider"), label("pedestrian", (1279, 719, 1279, 719))]),
        entry("negative", [label("traffic light")]), entry("empty", []),
        entry("day", [], "daytime"), entry("twilight", [], "dawn/dusk"),
        entry("unknown", [], "undefined"), entry("none", None),
        entry("mixed", [label("car"), label("pedestrian", crowd=True)]),
        entry("ambiguous", [label("other vehicle")]), entry("ignored", [label("car", ignored=True)])]
    root, ref = fixture(tmp_path, train, [entry("hold", [label("bus"), label("bicycle")])])
    for k, value in (("keep", 10), ("negative", 20), ("empty", 30)):
        jpeg(root, "train", k, value)
    jpeg(root, "val", "hold", 40)
    (root / "labels/det_20/det_test.json").write_text("invalid", encoding="utf8")
    result = night_manifest(root, ref)
    fit, hold = result["pools"]["candidate_only"], result["pools"]["external_holdout"]
    assert (fit["source_split"], hold["source_split"]) == ("train", "val")
    assert result["supervised_classes"] == list(range(8)) and result["scored_classes"] == [0, 5]
    assert result["deployment"] is False and len(hold["frames"]) == 1
    assert [t["class_id"] for t in hold["frames"][0]["targets"]] == [2, 4]
    assert (fit["counts"]["night"], fit["counts"]["accepted"], fit["counts"]["no_target"]) == (7, 3, 2)
    assert [r["reason"] for r in fit["deferred"]] == [
        "missing_labels", "crowd_or_ignore", "ambiguous_class", "crowd_or_ignore"]
    kept = next(r for r in fit["frames"] if r["clip_id"] == "keep")
    assert [t["class_id"] for t in kept["targets"]] == [0, 6, 5]
    assert kept["targets"][0]["box"] == [12, 15, 20, 35]
    assert kept["targets"][2]["box"] == [1279, 719, 1280, 720]


@pytest.mark.parametrize("kind", ["same_file", "same_pixels", "same_name", "same_video", "known_hash"])
def test_reject_split_or_project_leaks(tmp_path, kind):
    val_name = "a" if kind == "same_name" else "b"
    group = "CLIP.mp4" if kind == "same_video" else "holdout"
    root, ref = fixture(tmp_path, [entry("a", [], video="clip")], [entry(val_name, [], video=group)])
    left = jpeg(root, "train", "a", 55)
    right = jpeg(root, "val", val_name, 75)
    if kind in ("same_file", "same_pixels"):
        right.write_bytes(left.read_bytes() + (b"comment" if kind == "same_pixels" else b""))
    if kind == "known_hash":
        src = json.loads(ref.read_bytes())
        src["images"].append(dict(sha256=hashlib.sha256(left.read_bytes()).hexdigest()))
        ref.write_text(json.dumps(src), encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate|Cross-split"):
        night_manifest(root, ref)


def test_auxiliary_attributes_never_supply_boxes(tmp_path):
    root, ref = fixture(tmp_path, [entry("a", [label("pedestrian")], None)], [entry("b", [])])
    meta = tmp_path / "metadata"
    meta.mkdir()
    for k, v, key in [("train", 12, "a"), ("val", 124, "b")]:
        jpeg(root, k, key, v)
        (meta / f"bdd100k_labels_images_{k}.json").write_text(
            json.dumps([entry(key, [label("truck")])]), encoding="utf8")
    with pytest.raises(ValueError, match="No usable night"):
        night_manifest(root, ref)
    z = night_manifest(root, ref, meta)
    assert [r["class_id"] for r in z["pools"]["candidate_only"]["frames"][0]["targets"]] == [5]
    (meta / "bdd100k_labels_images_val.json").write_text(json.dumps([entry("b", [], "daytime")]), encoding="utf8")
    with pytest.raises(ValueError, match="Conflicting"):
        night_manifest(root, ref, meta)


@pytest.mark.parametrize("bad", [
    {"name": "../a.jpg"}, {"labels": [label("car", (12, 0, 11, 20))]},
    {"labels": [label("car", (0, 1, float("inf"), 50))]}, {"labels": [label("person", crowd="no")]},
    {"labels": [label("car", (False, 0, 2, 3))]}, {"videoName": "unsafe/name"}])
def test_invalid_metadata_is_not_a_background_frame(tmp_path, bad):
    root, ref = fixture(tmp_path, [{**entry("a", []), **bad}], [entry("b", [])])
    with pytest.raises(ValueError):
        night_manifest(root, ref)


def test_streamed_json_rejects_partial_and_duplicated_fields(tmp_path):
    p = tmp_path / "frames.json"
    frames = [dict(name="a", description="m" * 270000), dict(name="b")]
    p.write_text(json.dumps(frames), encoding="utf8")
    assert list(_frames(p)) == frames
    for s in ('[{"name":"a","name":"b"}]', '[{}', '[{},]', '[{}] {}', '{}'):
        p.write_text(s, encoding="utf8")
        with pytest.raises(ValueError):
            list(_frames(p))


def test_cli_never_overwrites_or_publishes_inside_data(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[2] / "scripts/prepare_bdd_night.py"
    spec = importlib.util.spec_from_file_location("bdd_local_cli", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    root, ref = fixture(tmp_path, [entry("a", [])], [entry("b", [])])
    jpeg(root, "train", "a", 55)
    jpeg(root, "val", "b", 75)
    project_ref = tmp_path / "data/processed/acdc_lost_and_found_yolo/manifest.json"
    project_ref.parent.mkdir(parents=True)
    project_ref.write_bytes(ref.read_bytes())
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    dest = tmp_path / "new-run/night.json"
    opts = ["--root", str(root), "--output", str(dest)]
    assert cli.main(opts) == 0
    old = dest.read_bytes()
    assert json.loads(old)["pools"]["candidate_only"]["counts"]["accepted"] == 1
    for p in (dest, root/"bad.json", tmp_path/"data/bad.json"):
        with pytest.raises(SystemExit) as error:
            cli.main(opts[:-1]+[str(p)])
        assert error.value.code == 2
    assert dest.read_bytes() == old and not (root/"bad.json").exists()
