"""Synthetic, isolated contracts for cleaning, COCO identity and joint exports."""

import json
from pathlib import Path

import pytest
import yaml
from _model_test_helpers import load_module, snapshot

from car_smart_assist.data.detection import (
    load_detection_data_config,
    read_detection_annotations,
    validate_detection_export,
)
from car_smart_assist.data.detection_joint import _joint_manifest_inputs
from car_smart_assist.data.joint_paths import resolve_joint_manifest
from car_smart_assist.data.preprocessing import load_invalid_entries


def test_official_index_rejects_outside_resolved_file_without_os_link_support(tmp_path, monkeypatch):
    from car_smart_assist.data.detection import prepare_detection_data

    helper = load_module("tests/unit/test_dataset_export_and_split_contracts.py", "review_paths")
    cfg = helper._full_detection_fixture(tmp_path)
    acdc = tmp_path / cfg["acdc_root"]
    name = "fog/test/example/redirect.png"
    entry = acdc / "rgb_anon" / name
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside")
    index = acdc / cfg["official_test_index"]
    index.write_text(json.dumps({"images": [{"file_name": name}], "annotations": []}), encoding="utf8")
    resolve = Path.resolve
    calls = []

    def redirected(path, *args, **kwargs):
        if path == entry:
            calls.append(path)
            return outside
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", redirected)
    with pytest.raises(ValueError, match="missing or outside"):
        prepare_detection_data(tmp_path, cfg)
    assert calls == [entry] and outside.read_bytes() == b"outside"
    assert not (tmp_path / cfg["output_root"]).exists()


@pytest.mark.parametrize("bad", [[], {}, {"invalid": None}, {"invalid": "bad.jpg"},
                                 {"invalid": ["a", 1]}, {"invalid": [""]}, {"invalid": ["  "]}])
def test_bad_cleaning_entries_never_turn_into_individual_paths(tmp_path, bad):
    path = tmp_path / "clean.json"
    original = json.dumps(bad).encode()
    path.write_bytes(original)
    with pytest.raises(ValueError) as error:
        load_invalid_entries(path, tmp_path)
    assert str(path) in str(error.value)
    assert path.read_bytes() == original


def test_cleaning_allows_empty_lists_and_resolves_only_the_archive_path(tmp_path):
    path = tmp_path / "clean.json"
    assert load_invalid_entries(path, tmp_path) == set()
    path.write_text('{"invalid":[]}', encoding="utf-8")
    assert load_invalid_entries(path, tmp_path) == set()
    member = "clips.zip::one/two.png"
    path.write_text(json.dumps({"invalid": ["image.png", member, member]}), encoding="utf-8")
    assert load_invalid_entries(path, tmp_path) == {
        str(tmp_path / "image.png"), str(tmp_path / "clips.zip") + "::one/two.png"
    }


def _base(tmp_path):
    # Only the synthetic exporter fixture is used, with a 4x4 image and three
    # artificial obstacle locations. No trainer is constructed or run.
    helper = load_module("tests/unit/test_training_state_and_dataset_integrity.py", "review_export")
    base = helper._write_base_export(tmp_path)
    helper._write_laf_fixture(tmp_path)
    path = base / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["images"][0]["boxes"] = [[0, 0.5, 0.5, 1, 1]]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    (base / "labels/train/frame.txt").write_text(
        "0 0.5000000000 0.5000000000 1.0000000000 1.0000000000\n", encoding="utf-8"
    )
    return path, manifest, helper._joint_config()


@pytest.mark.parametrize("bad", [0.0, 0.9, False, "0", 1, -1])
def test_ordinary_export_rejects_invalid_class_even_when_text_agrees(tmp_path, bad):
    path, manifest, _ = _base(tmp_path)
    assert validate_detection_export(path.parent, verify_hashes=True) == {"train": 1}
    manifest["images"][0]["boxes"][0][0] = bad
    path.write_text(json.dumps(manifest), encoding="utf-8")
    # Even for an out-of-range integer, deliberately make the label agree.
    if type(bad) is int:
        (path.parent / "labels/train/frame.txt").write_text(
            f"{bad} 0.5000000000 0.5000000000 1.0000000000 1.0000000000\n", encoding="utf-8"
        )
    with pytest.raises(ValueError, match="class"):
        validate_detection_export(path.parent, verify_hashes=True)


@pytest.mark.parametrize("boxes", [[], [[False, 0.5, 0.5, 1, 1]], [[0, 0.5, 0.5, 1, 1]]])
def test_configured_copy_must_describe_the_validated_export(tmp_path, boxes):
    path, manifest, cfg = _base(tmp_path)
    alias = path.with_name("alternate.json")
    cfg["acdc_manifest"] = str(alias.relative_to(tmp_path))
    manifest["images"][0]["boxes"] = boxes
    alias.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    before = snapshot(tmp_path)
    if boxes and type(boxes[0][0]) is int:
        result = _joint_manifest_inputs(tmp_path, cfg)["manifest"]
        known, = [r for r in result["images"] if r["dataset"] == "acdc"]
        assert known["boxes"] == [[0, 0.5, 0.5, 1, 1]] and known["supervised_classes"] == [0]
    else:
        with pytest.raises(ValueError, match="acdc_manifest"):
            _joint_manifest_inputs(tmp_path, cfg)
    assert snapshot(tmp_path) == before
    assert not (tmp_path / cfg["output_root"]).exists()


@pytest.mark.parametrize(("source", "bad"), [
    ("acdc", 1), ("acdc", 0.3), ("acdc", False),
    ("lost_and_found", 0), ("lost_and_found", 1.9), ("lost_and_found", True),
])
def test_joint_class_ids_are_exact_and_source_specific(tmp_path, source, bad):
    _, _, cfg = _base(tmp_path)
    doc = _joint_manifest_inputs(tmp_path, cfg)["manifest"]
    row = next(r for r in doc["images"] if r["dataset"] == source)
    good = 0 if source == "acdc" else 1
    row["boxes"] = [[good, 0.5, 0.5, 1, 1]]
    assert resolve_joint_manifest(doc)["images"] == doc["images"]
    row["boxes"][0][0] = bad
    with pytest.raises(ValueError, match="class"):
        resolve_joint_manifest(doc)
    row["boxes"] = []
    row["supervised_classes"] = [bool(good)]
    with pytest.raises(ValueError, match="coverage"):
        resolve_joint_manifest(doc)


@pytest.mark.parametrize("bad", [1.0, True, "1"])
def test_source_mapping_and_coco_ids_disallow_numeric_aliases(tmp_path, bad):
    cfg = dict(split_ratios=dict(train=.4, val=.2, calibration=.2, test=.2),
               seed=1, integrity_workers=1, crowd_policy="exclude_image", image_mode="copy",
               group_strategy="sequence", acdc_root="acdc", annotation_files=["instances.json"],
               classes=[dict(source_id=1, name="car")])
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"detection_data": cfg}, sort_keys=False), encoding="utf-8")
    assert load_detection_data_config(path)["classes"] == [{"source_id": 1, "name": "car"}]
    invalid = dict(cfg, classes=[dict(source_id=bad, name="car")])
    path.write_text(yaml.safe_dump({"detection_data": invalid}, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="source IDs"):
        load_detection_data_config(path)

    name = "night/train/example/frame.png"
    image = tmp_path / "acdc/rgb_anon" / name
    image.parent.mkdir(parents=True)
    image.write_bytes(b"metadata-only fixture")
    doc = dict(images=[dict(id=7, file_name=name, width=20, height=10)],
               categories=[dict(id=1, name="car")],
               annotations=[dict(id=2, image_id=7, category_id=1, bbox=[5, 2, 10, 6])])
    annotations = tmp_path / "acdc/instances.json"
    annotations.write_text(json.dumps(doc), encoding="utf-8")
    rows, _, _ = read_detection_annotations(tmp_path, cfg)
    assert rows[0].labels == ((0, 0.5, 0.5, 0.5, 0.6),)
    for categories in ([dict(id=bad, name="car")], doc["categories"] * 2):
        annotations.write_text(json.dumps(dict(doc, categories=categories)), encoding="utf-8")
        with pytest.raises(ValueError, match="Category IDs"):
            read_detection_annotations(tmp_path, cfg)
    doc["annotations"][0]["category_id"] = bad
    annotations.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="annotation class"):
        read_detection_annotations(tmp_path, cfg)
