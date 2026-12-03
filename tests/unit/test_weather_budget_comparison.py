"""Prefix-budget snapshots for the independent weather recovery recipe."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch

from car_smart_assist.config.weather_attention import load_weather_attention_config, validate_weather_attention_config
from car_smart_assist.perception import weather_attention_training as training
from test_weather_attention_early_stopping import TinyWeatherDataset, TinyWeatherModel

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/model/weather_attention_recovery_600_noearly.yaml"


def test_full_budget_recipe_and_backward_compatibility():
    full = load_weather_attention_config(CONFIG)
    original = load_weather_attention_config(ROOT / "configs/model/weather_attention_recovery_300.yaml")
    assert full.candidate_only and full.device == "cuda:0"
    assert (full.train["epochs"], full.train["schedule_epochs"], full.train["comparison_epoch"]) == (600, 600, 300)
    assert full.train["early_stopping"]["enabled"] is False
    assert "comparison_epoch" not in original.train and original.train["early_stopping"]["enabled"]
    assert full.backbone == original.backbone and full.head == original.head and full.loss == original.loss
    assert full.data == original.data and full.evaluation == original.evaluation
    assert full.checkpoint_root != original.checkpoint_root and full.report_dir != original.report_dir
    other = set(original.train) - {"epochs", "schedule_epochs", "early_stopping"}
    assert all(full.train[k] == original.train[k] for k in other)
    for value in (0, True, 600, 601):
        with pytest.raises(ValueError, match="comparison_epoch"):
            validate_weather_attention_config(replace(full, train={**full.train, "comparison_epoch": value}))


@pytest.mark.parametrize("late_score,final_epoch", [(0.9, 3), (0.7, 1)])
def test_seal_resume_and_calibrate_real_winners(tmp_path, monkeypatch, late_score, final_epoch):
    base = load_weather_attention_config(CONFIG)
    cfg = replace(
        base, device="cpu", checkpoint_root="weights", report_dir="reports", report_file="reports/report.md",
        train={**base.train, "comparison_epoch": 2, "epochs": 3, "schedule_epochs": 3,
               "warmup_epochs": 0, "batch_size": 2, "amp": False, "channels_last": False},
    )
    sets = {s:TinyWeatherDataset(s) for s in ("train","validation","calibration","test")}
    split_info = {"signature": cfg.evaluation["expected_split_signature"]}
    w = tmp_path/"pretrained"; w.write_bytes(b"fixture")
    monkeypatch.setattr(training,"ensure_pretrained_weights",lambda *_:w)
    monkeypatch.setattr(training,"_candidate_preflight_inputs",lambda *_:{"pretrained_sha256":sha256(w.read_bytes()).hexdigest()})
    monkeypatch.setattr(training,"WeatherAttention",lambda *_:TinyWeatherModel())
    monkeypatch.setattr(training,"attention_sampling_weights",lambda *_:torch.ones(2))
    monkeypatch.setattr(training,"_augment",lambda pixels,_cfg:pixels)
    monkeypatch.setattr(training,"batch_images",lambda ds,indices,*args:torch.ones((len(indices),1)))
    monkeypatch.setattr(training,"masked_weather_loss",lambda logits,*args:logits.square().mean())
    monkeypatch.setattr(training,"optimize_attention_inference",lambda model:model)
    monkeypatch.setattr(training,"detailed_metrics",lambda *_:{"samples":2})
    monkeypatch.setattr(training,"model_report",lambda *_:None)
    scores = iter([0.8, 0.79, late_score])
    states = []
    calibration_epochs = []

    def probabilities(model, ds, *_):
        if ds is sets["validation"]:
            states.append({k:v.detach().clone() for k,v in model.state_dict().items()})
            return np.zeros((2,4))
        assert ds is sets["calibration"]
        matching = [i for i,s in enumerate(states, 1)
                    if all(torch.equal(s[k],v) for k,v in model.state_dict().items())]
        assert len(matching) == 1
        calibration_epochs.extend(matching)
        return np.full((2,4), 0.1 * matching[0])

    def select(ds, values, _cfg):
        if ds is sets["validation"]:
            return {}, {"score":next(scores), "per_attribute":{n:{"source_balanced_ap":0.5} for n in cfg.attributes}}
        return dict.fromkeys(cfg.attributes, float(values[0,0])), {}

    monkeypatch.setattr(training,"attention_probabilities",probabilities)
    monkeypatch.setattr(training,"balanced_thresholds",select)
    write = training.write_json

    def interrupt(path, value, **kwargs):
        if path.name == "progress.json" and value["epoch"] == 2:
            raise InterruptedError("after the committed midpoint")
        write(path,value,**kwargs)

    # Interrupt after the boundary's paired last.pt has committed, then try a corrupted snapshot.
    monkeypatch.setattr(training,"write_json",interrupt)
    with pytest.raises(InterruptedError,match="committed midpoint"):
        training.train_attention(cfg,tmp_path,sets,split_info)
    monkeypatch.setattr(training,"write_json",write)
    prefix = tmp_path/"weights/best_through_2.pt"
    original = prefix.read_bytes()
    snapshot = torch.load(prefix,map_location="cpu",weights_only=True)
    assert snapshot["epoch"] == 1 and [row["epoch"] for row in snapshot["budget_history"]] == [1,2]
    assert [row["selection"]["score"] for row in snapshot["budget_history"]] == [0.8,0.79]
    assert all(torch.equal(states[0][k],v) for k,v in snapshot["model_state"].items())
    prefix.write_bytes(b"wrong snapshot")
    with pytest.raises(ValueError,match="预算中点快照"):
        training.train_attention(cfg,tmp_path,sets,split_info,continue_only=True)
    prefix.write_bytes(original)
    _, result = training.train_attention(cfg,tmp_path,sets,split_info,continue_only=True)
    last = torch.load(tmp_path/"weights/last.pt",map_location="cpu",weights_only=True)
    final = torch.load(tmp_path/"weights/best.pt",map_location="cpu",weights_only=True)
    assert last["epoch"] == 3 and result["termination_reason"] == "budget_completed"
    assert last["budget_snapshot_sha256"] == sha256(original).hexdigest()
    assert prefix.read_bytes() == original
    assert final["epoch"] == final_epoch and result["best_epoch"] == final_epoch
    assert all(torch.equal(states[final_epoch-1][k],v) for k,v in final["model_state"].items())
    assert final["decision_thresholds"]["rain"] == pytest.approx(0.1*final_epoch)
    comparison = result["budget_comparison"]
    assert comparison["best_epoch_through_boundary"] == 1 and comparison["validation_score_through_boundary"] == 0.8
    assert comparison["same_model_state"] is (final_epoch == 1)
    if final_epoch == 3:
        assert calibration_epochs == [3,1] and comparison["evaluated_as"] == "best_through_2"
        entry = result["candidates"]["best_through_2"]
        assert entry["thresholds"]["rain"] == pytest.approx(0.1)
        assert entry["sha256"] == sha256(Path(entry["checkpoint"]).read_bytes()).hexdigest()
    else:
        assert calibration_epochs == [1] and comparison["evaluated_as"] == "attention_asl"
        assert "candidates" not in result and not prefix.with_name("best_through_2_calibrated.pt").exists()
