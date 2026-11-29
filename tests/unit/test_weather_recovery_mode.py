from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from _model_test_helpers import ROOT


def _load_configs():
    from car_smart_assist.config.weather_attention import load_weather_attention_config

    source = load_weather_attention_config(ROOT / "configs/model/weather_attention_retrain_300.yaml")
    recovery = load_weather_attention_config(ROOT / "configs/model/weather_attention_recovery_300.yaml")
    return source, recovery


def test_recovery_recipe_keeps_the_approved_retrain_contract_and_isolates_outputs():
    source, recovery = _load_configs()

    assert recovery.candidate_only is True
    assert recovery.device == "cuda:0"
    assert recovery.train == source.train
    assert recovery.data == source.data
    assert recovery.head == source.head
    assert recovery.loss == source.loss
    assert recovery.backbone == source.backbone
    assert recovery.image_size == source.image_size
    assert recovery.evaluation["expected_split_signature"] == (
        "c54d1d21012e8bd4487591f1435964d1f445343df441b62631241d3ce83b9613"
    )
    assert not {
        "old_config",
        "old_checkpoint",
        "asl_config",
        "asl_checkpoint",
        "attention_references",
    }.intersection(recovery.evaluation)
    assert recovery.checkpoint_root == "artifacts/checkpoints/weather_attention_recovery_300"
    assert recovery.report_dir == "artifacts/reports/weather_attention_recovery_300"
    assert recovery.report_file == "artifacts/reports/weather_attention_recovery_300/REPORT.md"
    assert recovery.checkpoint_root != source.checkpoint_root
    assert recovery.report_dir != source.report_dir


def test_legacy_attention_recipe_stays_strict_and_accepts_declared_references():
    from car_smart_assist.config.weather_attention import load_weather_attention_config

    legacy = load_weather_attention_config(ROOT / "configs/model/weather_attention_a.yaml")
    retrain = load_weather_attention_config(ROOT / "configs/model/weather_attention_retrain_300.yaml")

    assert legacy.candidate_only is False
    assert "reference_mode" not in legacy.evaluation
    assert legacy.evaluation["old_checkpoint"]
    assert legacy.evaluation["asl_checkpoint"]
    assert "attention_references" not in legacy.evaluation
    assert retrain.candidate_only is False
    assert set(retrain.evaluation["attention_references"]) == {"baseline_a85"}


@pytest.mark.parametrize(
    "field,value",
    [
        ("old_config", "configs/model/weather_classifier.yaml"),
        ("old_checkpoint", "artifacts/checkpoints/weather_attributes/best.pt"),
        ("asl_config", "configs/model/weather_pyramid.yaml"),
        ("asl_checkpoint", "artifacts/checkpoints/weather_pyramid/asl/best.pt"),
        ("attention_references", {"baseline_a85": {"config": "old.yaml", "checkpoint": "old.pt"}}),
    ],
)
def test_candidate_only_configuration_rejects_any_legacy_reference(field, value):
    from car_smart_assist.config.weather_attention import validate_weather_attention_config

    _, recovery = _load_configs()
    invalid = replace(recovery, evaluation={**recovery.evaluation, field: value})

    with pytest.raises(ValueError):
        validate_weather_attention_config(invalid)


@pytest.mark.parametrize("signature", ["ABCDEF", "0" * 63, "not-a-signature"])
def test_recovery_configuration_rejects_malformed_split_signatures(signature):
    from car_smart_assist.config.weather_attention import validate_weather_attention_config

    _, recovery = _load_configs()
    invalid = replace(
        recovery,
        evaluation={**recovery.evaluation, "expected_split_signature": signature},
    )

    with pytest.raises(ValueError):
        validate_weather_attention_config(invalid)


def test_strict_configuration_cannot_claim_a_recovery_split_signature():
    from car_smart_assist.config.weather_attention import validate_weather_attention_config

    source, _ = _load_configs()
    invalid = replace(
        source,
        evaluation={
            **source.evaluation,
            "expected_split_signature": "c54d1d21012e8bd4487591f1435964d1f445343df441b62631241d3ce83b9613",
        },
    )

    with pytest.raises(ValueError):
        validate_weather_attention_config(invalid)


def _recovery_preflight_profile(cfg, candidate_inputs):
    from car_smart_assist.config.weather_attention import attention_model_config

    return {
        "reference_mode": "candidate_only",
        "candidate_inputs": candidate_inputs,
        "finite_forward_backward": True,
        "backbone_bn_frozen": True,
        "fusion_max_absolute_logit_error": 0.0,
        "model_config": attention_model_config(cfg),
        "backbone_training": {
            "fine_tune_from": cfg.backbone["fine_tune_from"],
            "freeze_epochs": cfg.backbone["freeze_epochs"],
            "probe_epoch": cfg.backbone["freeze_epochs"] + 1,
        },
        "split_signature": cfg.evaluation["expected_split_signature"],
        "batch_size": cfg.train["batch_size"],
        "channels_last": cfg.train["channels_last"],
        "swad": cfg.train.get("swad"),
        "l2_sp_coefficient": cfg.train.get("l2_sp", 0.0),
    }


def test_old_or_incomplete_preflight_cannot_authorize_recovery_training(tmp_path, monkeypatch):
    from car_smart_assist.perception import weather_attention_training as training

    _, cfg = _load_configs()
    cfg = replace(cfg, device="cpu")
    split_info = {"signature": cfg.evaluation["expected_split_signature"]}
    inputs = {"device": "cpu", "pretrained_sha256": "a" * 64, "recipe": "fixed"}
    monkeypatch.setattr(training, "_candidate_preflight_inputs", lambda *_: inputs)
    path = tmp_path / cfg.report_dir / "preflight.json"
    path.parent.mkdir(parents=True)
    profile = _recovery_preflight_profile(cfg, inputs)

    path.write_text(json.dumps({k: v for k, v in profile.items() if k != "reference_mode"}), encoding="utf-8")
    with pytest.raises(ValueError):
        training.require_attention_preflight(cfg, tmp_path, split_info)

    profile["reference_mode"] = "strict"
    path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError):
        training.require_attention_preflight(cfg, tmp_path, split_info)

    profile["reference_mode"] = "candidate_only"
    path.write_text(json.dumps(profile), encoding="utf-8")
    assert training.require_attention_preflight(cfg, tmp_path, split_info) == profile


def test_recovery_preflight_rejects_a_different_split_before_hashing(tmp_path):
    from car_smart_assist.perception import weather_attention_training as training

    _, cfg = _load_configs()
    with pytest.raises(ValueError, match="数据划分"):
        training._candidate_preflight_inputs(
            cfg,
            tmp_path,
            {"signature": "0" * 64},
            torch.device("cpu"),
        )


def test_recovery_preflight_checks_the_complete_backbone_digest(tmp_path):
    from car_smart_assist.perception.weather_attention_training import _candidate_preflight_inputs

    _, cfg = _load_configs()
    weights = tmp_path / "wrong-backbone.pth"
    weights.write_bytes(b"not the configured MobileNetV3 ImageNet V2 weights")
    candidate = replace(
        cfg,
        backbone={**cfg.backbone, "weights_file": str(weights)},
    )

    with pytest.raises(ValueError, match="SHA-256"):
        _candidate_preflight_inputs(
            candidate,
            Path("."),
            {"signature": candidate.evaluation["expected_split_signature"]},
            torch.device("cpu"),
        )


def test_candidate_evaluation_reports_real_source_metrics_without_loading_references(
    tmp_path, monkeypatch
):
    from car_smart_assist.config.weather_attention import load_weather_attention_config
    from car_smart_assist.data.weather_pyramid import WeatherSample
    from car_smart_assist.perception import weather_attention_training as training

    cfg = load_weather_attention_config(ROOT / "configs/model/weather_attention_recovery_300.yaml")
    cfg = replace(
        cfg,
        device="cpu",
        checkpoint_root="weights",
        report_dir="reports",
        report_file="reports/REPORT.md",
    )
    thresholds = {name: 0.5 for name in cfg.attributes}
    labels = [(1, 0, 0, 1), (0, 1, 1, 0), (0, 0, 0, 0)]
    test_samples = [
        WeatherSample(row, f"acdc:{index}", "fog", path=tmp_path / f"acdc-{index}.png")
        for index, row in enumerate(labels)
    ] + [
        WeatherSample(row, f"pab:{index}", "rain", archive_path=tmp_path / "pab.zip",
                      member=f"scene/{index}.png")
        for index, row in enumerate(labels)
    ]
    targets = np.asarray(labels * 2, dtype=np.float32)
    probabilities = np.asarray(
        [[0.9, 0.1, 0.1, 0.9], [0.1, 0.9, 0.9, 0.1], [0.1, 0.1, 0.1, 0.1]] * 2,
        dtype=np.float32,
    )
    dataset = SimpleNamespace(
        samples=test_samples,
        targets=targets,
        mask=np.ones((len(test_samples), 4), dtype=np.float32),
    )

    monkeypatch.setattr(training, "select_device", lambda *_: torch.device("cpu"))
    monkeypatch.setattr(training, "attention_probabilities", lambda *_: probabilities.copy())
    monkeypatch.setattr(training, "load_weather_config", lambda *_: pytest.fail("loaded old CNN config"))
    monkeypatch.setattr(training, "load_weather_pyramid_config", lambda *_: pytest.fail("loaded old ASL config"))
    monkeypatch.setattr(training.WeatherPredictor, "from_checkpoint",
                        lambda *_: pytest.fail("loaded old CNN checkpoint"))
    monkeypatch.setattr(training.WeatherPyramidPredictor, "from_checkpoint",
                        lambda *_: pytest.fail("loaded old ASL checkpoint"))
    monkeypatch.setattr(training.WeatherAttentionPredictor, "from_checkpoint",
                        lambda *_: pytest.fail("loaded old A85 checkpoint"))
    monkeypatch.setattr(training, "load_attention_reference_metadata",
                        lambda *_: pytest.fail("loaded old A85 metadata"))
    trained = {
        "thresholds": thresholds,
        "best_epoch": 34,
        "selected_epoch": 34,
        "trained_through_epoch": 74,
        "termination_reason": "early_stopping",
        "baseline_hashes": {},
    }
    split_info = {
        "signature": cfg.evaluation["expected_split_signature"],
        "manifest": "synthetic members",
        "splits": {"test": {"samples": 6}},
    }

    result = training.compare_attention(
        cfg,
        tmp_path,
        {"test": dataset, "calibration": dataset},
        split_info,
        object(),
        trained,
    )

    assert set(result["models"]) == {"attention_asl"}
    assert result["reference_mode"] == "candidate_only"
    assert result["default_pipeline_promoted"] is False
    assert set(result["excluded_references"]) == {"original", "pyramid_asl", "baseline_a85"}
    model_result = result["models"]["attention_asl"]["test"]
    assert model_result["by_source"]["acdc"]["per_attribute"]["rain"]["f1"] == 1.0
    assert model_result["by_source"]["pixel_accurate"]["per_attribute"]["rain"]["f1"] == 1.0
    comparison = json.loads((tmp_path / "reports/comparison.json").read_text(encoding="utf-8"))
    assert set(comparison["models"]) == {"attention_asl"}
    with (tmp_path / "reports/test_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(test_samples) * len(cfg.attributes) == 24
    assert {row["model"] for row in rows} == {"attention_asl"}
    assert {(row["sample"], row["attribute"]) for row in rows} == {
        (str(sample.path.resolve()) if sample.path else f"{sample.archive_path.resolve()}::{sample.member}",
         attribute)
        for sample in test_samples
        for attribute in cfg.attributes
    }
    assert all(row["known"] == "1" for row in rows)
    for index, sample in enumerate(test_samples):
        identifier = (
            str(sample.path.resolve())
            if sample.path
            else f"{sample.archive_path.resolve()}::{sample.member}"
        )
        for attribute_index, attribute in enumerate(cfg.attributes):
            row = next(
                item for item in rows
                if item["sample"] == identifier and item["attribute"] == attribute
            )
            expected = int(float(probabilities[index, attribute_index]) >= thresholds[attribute])
            assert float(row["threshold"]) == thresholds[attribute]
            assert row["prediction"] == str(expected)

    report = (tmp_path / cfg.report_file).read_text(encoding="utf-8")
    assert "### 分来源雨识别" in report
    assert "| acdc | 1 | 2 | 100.00% | 100.00% | 100.00% |" in report
    assert "| pixel_accurate | 1 | 2 | 100.00% | 100.00% | 100.00% |" in report
