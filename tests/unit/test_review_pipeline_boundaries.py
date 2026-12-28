"""Entry point, fail-closed gate and classifier boundary regressions."""

import importlib
import json
import math
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from car_smart_assist.advisory.schema import PerceptionResult, TargetDirection, TargetObject
from car_smart_assist.cli import main as cli
from car_smart_assist.inference.pipeline import InferencePipeline
from car_smart_assist.perception.visibility.gate import VisibilityLevel, VisibilityVerdict
from car_smart_assist.perception.weather_attention import WeatherAttentionPredictor
from car_smart_assist.perception.weather_attention_training import attention_probabilities

ROOT = Path(__file__).resolve().parents[2]


def test_declared_console_entry_help_needs_no_model(monkeypatch, capsys):
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    module, name = manifest["project"]["scripts"]["car-smart-assist"].split(":")
    entry = getattr(importlib.import_module(module), name)
    monkeypatch.setattr(sys, "argv", ["car-smart-assist", "--help"])
    monkeypatch.setitem(sys.modules, "car_smart_assist.inference.pipeline", None)
    with pytest.raises(SystemExit) as status:
        entry()
    assert status.value.code == 0
    help_text = capsys.readouterr().out
    assert "--image-range" in help_text and "--recovery-dir" in help_text


@pytest.mark.parametrize("mode", ["editable", "installed", "script"])
def test_real_cli_args_find_project_and_forward_image_range(mode, tmp_path, monkeypatch, capsys):
    root = tmp_path / "project"
    root.mkdir()
    (root / "pyproject.toml").touch()
    (root / "model.yaml").write_text("visibility: {tag: fixture}", encoding="utf-8")
    monkeypatch.chdir(root if mode == "installed" else tmp_path)
    if mode == "script":
        from _model_test_helpers import load_module

        entry = load_module("scripts/run_pipeline.py", "review_demo_cli")
        monkeypatch.setattr(entry, "__file__", str(root / "scripts/run_pipeline.py"))
    else:
        entry = cli
        source = root / "src" if mode == "editable" else tmp_path / "site-packages"
        monkeypatch.setattr(cli, "__file__", str(source / "car_smart_assist/cli/main.py"))

    def fake_batch(images):
        frame, control = images
        assert frame.data == Path("demo.png") and frame.value_range == (0, 4095)
        assert control.shape == (1080, 1920, 3) and not control.any()
        return [SimpleNamespace(to_dict=lambda: {"ok": True}) for _ in images]

    factory = Mock(return_value=SimpleNamespace(run_batch=fake_batch))
    monkeypatch.setattr(InferencePipeline, "from_config", factory)
    monkeypatch.setattr(sys, "argv", ["car-smart-assist", "--config", "model.yaml", "--device", "cpu",
                                     "--image", "demo.png", "--image-range", "0", "4095", "--json"])
    assert entry.main() == 0
    assert factory.call_args.args == ({"tag": "fixture"},)
    assert factory.call_args.kwargs["project_root"] == root.resolve()
    assert factory.call_args.kwargs["device"] == "cpu"
    assert json.loads(capsys.readouterr().out)[0] == {"name": "demo.png", "ok": True}
    monkeypatch.setattr(sys, "argv", ["car-smart-assist", "--config", "missing.yaml"])
    assert entry.main() == 2
    assert factory.call_count == 1


def _pipeline(verdicts):
    detector = Mock()
    detector.predict.return_value = PerceptionResult(
        visibility_level="visible", object_detection_available=True, road_obstacle_detection_available=True,
    )
    return InferencePipeline(
        scorer=SimpleNamespace(score_arrays=lambda images: [object() for _ in images]),
        gate=SimpleNamespace(judge_many=lambda scores: verdicts),
        weather_predictor=None, predictor=detector, gate_input_size=(8, 8),
    )


@pytest.mark.parametrize("bad", [None, object(), VisibilityVerdict("blind", "wrong type")])
def test_invalid_item_rejects_whole_gate_batch_before_perception(bad):
    visible = VisibilityVerdict(VisibilityLevel.VISIBLE, "clear", information=0.9)
    pipe = _pipeline([visible, bad])
    pipe.weather_predictor = Mock()
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    first, broken, last = pipe.run_batch([rgb, b"not an image", rgb])
    assert "input" in broken.skipped and "gate" not in broken.skipped
    for item in (first, last):
        assert "gate" in item.skipped and "perception" in item.skipped
        assert item.visibility is None and item.perception is None
        assert item.advisory.source == "fallback" and item.advisory.should_takeover
        assert not item.blocked
        json.dumps(item.to_dict(), allow_nan=False)
    pipe.weather_predictor.predict.assert_not_called()
    pipe.predictor.predict.assert_not_called()


def test_valid_verdict_keeps_blind_and_visible_frames_distinct():
    pipe = _pipeline([VisibilityVerdict(VisibilityLevel.BLIND, "blocked", information=0),
                      VisibilityVerdict(VisibilityLevel.VISIBLE, "clear", information=1)])
    blind, clear = pipe.run_batch([np.zeros((8, 8, 3), dtype=np.uint8)] * 2)
    assert blind.blocked and blind.advisory.should_takeover and blind.perception is None
    assert not clear.blocked and clear.perception.visibility_level == "visible"
    assert "gate" not in clear.skipped
    assert pipe.predictor.predict.call_count == 1


@pytest.mark.parametrize("direction", [TargetDirection.LEADING, TargetDirection.ONCOMING])
def test_nearest_preserves_string_direction_order_and_excludes_bad_distances(direction):
    def obj(value, d=direction):
        return TargetObject(category="car", direction=d, distance_m=value)

    invalid = [obj(d) for d in (None, False, -1, math.nan, math.inf, -math.inf, "1", 10**400)]
    other = TargetDirection.LEADING if direction is TargetDirection.ONCOMING else TargetDirection.ONCOMING
    result = PerceptionResult(objects=[*invalid, obj(0, other), obj(0, "lead")])
    field = "nearest_" + direction.value
    assert getattr(result, field) is None
    first = obj(3, direction.value)
    result.objects.extend([obj(10), first, obj(3)])
    assert getattr(result, field) is first
    zero = obj(0)
    result.objects.append(zero)
    assert getattr(result, field) is zero


class Images:
    images = np.zeros((3, 8, 8, 3), np.uint8)

    def __len__(self):
        return len(self.images)


def weather(outputs):
    cfg = SimpleNamespace(attributes=("fog", "rain", "snow", "night"), image_size=(8, 8),
                          evaluation={"batch_size": 2}, train={"channels_last": False})
    model = Mock(side_effect=outputs)
    return WeatherAttentionPredictor(model, cfg, dict.fromkeys(cfg.attributes, 0.5), torch.device("cpu"))


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan, "column", "extra_row"])
def test_weather_invalid_logits_cannot_saturate_or_broadcast(bad):
    def invalid(n):
        if bad == "column":
            return torch.zeros(n, 1)
        if bad == "extra_row":
            return torch.zeros(n + 1, 4)
        return torch.full((n, 4), bad)

    predictor = weather([invalid(1), invalid(2)])
    with pytest.raises(ValueError):
        predictor.predict(Images.images[0])
    with pytest.raises(ValueError):
        attention_probabilities(predictor.model, Images(), predictor.cfg, predictor.device)


def test_weather_finite_logits_preserve_order_saturation_and_tail_batch():
    first = torch.tensor([[1000.0, -1000.0, 0.0, math.log(3)]])
    predictor = weather([first, torch.cat([first, -first]), torch.zeros(1, 4)])
    prediction = predictor.predict(Images.images[0])
    assert prediction.attributes == ("fog", "snow", "night")
    assert prediction.probabilities == pytest.approx(dict(fog=1, rain=0, snow=0.5, night=0.75))
    result = attention_probabilities(predictor.model, Images(), predictor.cfg, predictor.device)
    np.testing.assert_allclose(result, [[1, 0, .5, .75], [0, 1, .5, .25], [.5, .5, .5, .5]], atol=1e-7)
