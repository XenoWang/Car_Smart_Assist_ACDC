"""Evaluator control flow: two-pass calibration, test lock, and atomic reports."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from car_smart_assist.config.detection import YOLO_POSTPROCESS_VERSION


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_detection.py"
SPEC = importlib.util.spec_from_file_location("evaluate_detection_under_test", SCRIPT)
assert SPEC and SPEC.loader
evaluate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluate)


class _Box:
    map50 = 0.5
    map = 0.25
    ap_class_index = np.array([0])
    all_ap = np.array([[0.5] * 10])
    px = np.array([0.03, 0.3])
    f1_curve = np.array([[0.2, 0.8]])


def _fake_backend(monkeypatch, output, calls):
    monkeypatch.setattr(evaluate, "__file__", str(output / "scripts" / "evaluate_detection.py"))
    (output / "README.md").write_bytes(b"fixture checkpoint")
    sizes = []

    class Validator:
        pass

    monkeypatch.setitem(
        sys.modules,
        "car_smart_assist.perception.joint_yolo_backend",
        SimpleNamespace(DeploymentValidator=Validator, JointValidator=Validator),
    )

    class Model:
        names = {0: "car"}

        def val(self, **kwargs):
            validator = kwargs["validator"]
            mode = validator.postprocess_mode
            calls.append((kwargs["split"], mode, validator.locked_confidence))
            sizes.append(kwargs["imgsz"])
            metrics = SimpleNamespace(box=_Box())
            if mode == evaluate.YOLO_LOCKED_MODE:
                metrics.operating_iou50 = {
                    "per_class": {"car": {"precision": 0.75, "recall": 0.6, "f1": 2 / 3}},
                    "macro": {"precision": 0.75, "recall": 0.6, "f1": 2 / 3},
                }
            return metrics

    def validate_export(path, verify_hashes=False, **_kwargs):
        assert verify_hashes is True

    from car_smart_assist.data import detection
    monkeypatch.setattr(detection, "validate_detection_export", validate_export)
    monkeypatch.setattr(evaluate, "load_yolo_model", lambda root, checkpoint: Model())
    monkeypatch.setattr(
        evaluate,
        "load_yolo_config",
        lambda path: {
            "checkpoint": "README.md",
            "data": "README.md",
            "calibration_file": "formal/calibration.json",
            "device": "cpu",
            "inference": {"imgsz": 32, "confidence": 0.1, "iou": 0.5, "max_det": 10},
            "train": {"batch": 1, "workers": 0},
        },
    )
    monkeypatch.setattr(evaluate, "calibration_identity", lambda *args, **kwargs: {"schema_version": 2})
    monkeypatch.setattr(evaluate, "resolve_yolo_device", lambda device: "cpu")
    original_read_text = Path.read_text

    def read_text(path, *args, **kwargs):
        if path.name == "manifest.json":
            return json.dumps({"classes": ["car"], "signature": "fixture", "images": []})
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    return sizes


def _write_saved_calibration(monkeypatch, path, confidence, car_threshold):
    from car_smart_assist.perception import yolo_postprocess

    # Isolate model identity while exercising the real versioned file reader.
    monkeypatch.setattr(yolo_postprocess, "calibration_identity", lambda *args: {"schema_version": 2})
    payload = {
        "schema_version": 2,
        "split": "calibration",
        "passes": ["proposal_sweep", "locked"],
        "confidence_threshold": confidence,
        "class_confidence_thresholds": {"car": car_threshold},
        "class_threshold_sources": {"car": "calibration_class_f1_proposal"},
    }
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path.read_bytes()


def test_calibration_runs_proposal_then_locked_and_publishes_only_complete_payload(tmp_path, monkeypatch):
    calls = []
    _fake_backend(monkeypatch, tmp_path, calls)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--split", "calibration", "--output-dir", str(tmp_path)])

    result = evaluate.main()

    assert result == 0
    assert [call[1] for call in calls] == [evaluate.YOLO_PROPOSAL_MODE, evaluate.YOLO_LOCKED_MODE]
    assert calls[1][2] == pytest.approx(0.3)
    calibration = tmp_path / YOLO_POSTPROCESS_VERSION / "calibration.json"
    payload = json.loads(calibration.read_text(encoding="utf-8"))
    assert payload["passes"] == [evaluate.YOLO_PROPOSAL_MODE, evaluate.YOLO_LOCKED_MODE]
    assert payload["class_confidence_thresholds"] == {"car": pytest.approx(0.3)}
    assert payload["threshold_source"] == "calibration"
    assert payload["threshold_selection_scope"] == "F1 proposal curves; not a global optimum under formal budgets"
    assert "calibration_source_file" not in payload


def test_test_split_uses_locked_calibration_without_selecting_thresholds(tmp_path, monkeypatch):
    calls = []
    _fake_backend(monkeypatch, tmp_path, calls)
    calibration = tmp_path / YOLO_POSTPROCESS_VERSION / "calibration.json"
    original = _write_saved_calibration(monkeypatch, calibration, 0.42, 0.63)
    monkeypatch.setattr(
        evaluate, "select_thresholds",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("test split selected thresholds")),
    )
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--split", "test", "--output-dir", str(tmp_path)])

    result = evaluate.main()

    assert result == 0
    assert [call[1] for call in calls] == [evaluate.YOLO_AP_MODE, evaluate.YOLO_LOCKED_MODE]
    assert calls[1][2] == pytest.approx(0.42)
    report = json.loads((tmp_path / YOLO_POSTPROCESS_VERSION / "test.json").read_text(encoding="utf-8"))
    assert report["threshold_source"] == "calibration"
    assert report["threshold_selection_scope"] == "existing matching calibration"
    assert Path(report["calibration_source_file"]) == calibration
    assert report["class_confidence_thresholds"] == {"car": 0.63}
    assert report["class_threshold_sources"] == {"car": "calibration_class_f1_proposal"}
    assert calibration.read_bytes() == original
    assert report["operating_macro_f1_iou50"] == pytest.approx(2 / 3)




@pytest.mark.parametrize("split", ["val", "test"])
def test_baseline_reads_deployment_calibration_into_new_output_without_recalibrating(tmp_path, monkeypatch, split):
    calls = []
    _fake_backend(monkeypatch, tmp_path, calls)
    calibration = tmp_path / "formal" / YOLO_POSTPROCESS_VERSION / "calibration.json"
    original = _write_saved_calibration(monkeypatch, calibration, 0.42, 0.57)
    read_calibration = evaluate.load_calibration
    loaded = []

    def load(*args, **kwargs):
        loaded.append(kwargs["output_dir"])
        return read_calibration(*args, **kwargs)

    monkeypatch.setattr(evaluate, "load_calibration", load)
    monkeypatch.setattr(evaluate, "select_thresholds", lambda *a, **k: pytest.fail("Must not recalibrate"))
    output = tmp_path / "fresh"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--split", split, "--output-dir", str(output),
                                      "--use-deployment-calibration"])
    assert evaluate.main() == 0
    assert loaded == [None]  # Read configured source; new output is not the calibration source.
    assert calls == [(split, evaluate.YOLO_AP_MODE, None), (split, evaluate.YOLO_LOCKED_MODE, 0.42)]
    report = json.loads((output / YOLO_POSTPROCESS_VERSION / (split + ".json")).read_text(encoding="utf-8"))
    assert report["threshold_source"] == "calibration"
    assert report["threshold_selection_scope"] == "existing matching deployment calibration"
    assert Path(report["calibration_source_file"]) == calibration
    assert report["class_confidence_thresholds"] == {"car": 0.57}
    assert calibration.read_bytes() == original
    assert not (output / YOLO_POSTPROCESS_VERSION / "calibration.json").exists()


def test_baseline_existing_report_is_refused_before_model_or_calibration(tmp_path, monkeypatch, capsys):
    calls = []
    _fake_backend(monkeypatch, tmp_path, calls)
    marker = tmp_path / "old.json"
    marker.write_bytes(b"old report")
    monkeypatch.setattr(evaluate, "load_yolo_model", lambda *a: pytest.fail("Must reject before model loading"))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--split", "val", "--diagnostics",
                                      "--output-dir", str(tmp_path)])
    assert evaluate.main() == 2
    assert "Baseline output already exists" in capsys.readouterr().err
    assert marker.read_bytes() == b"old report"
    assert calls == []


def test_diagnostic_capture_must_cover_evaluated_images(tmp_path, monkeypatch, capsys):
    from contextlib import contextmanager
    calls = []
    _fake_backend(monkeypatch, tmp_path, calls)
    @contextmanager
    def scope(*args, **kwargs):
        yield Path("unused.yaml"), {"images": [{"split": "val"}]}, None
    monkeypatch.setattr(evaluate, "detection_data_scope", scope)
    output = tmp_path / "fresh"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--split", "val", "--diagnostics", "--output-dir", str(output)])
    # This mock backend deliberately does not traverse any image. It must not publish a successful diagnostic.
    assert evaluate.main() == 2
    assert "Diagnostic frame coverage" in capsys.readouterr().err
    assert not (output / YOLO_POSTPROCESS_VERSION / "val.json").exists()


def test_atomic_report_failure_preserves_existing_file(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    path.write_text('{"old": true}', encoding="utf-8")
    monkeypatch.setattr(evaluate.json, "dump", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")))

    with pytest.raises(OSError, match="disk full"):
        evaluate.atomic_json(path, {"new": True})

    assert path.read_text(encoding="utf-8") == '{"old": true}'
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    ("destination", "reason"),
    [
        ("omitted", "new independent --output-dir"),
        ("formal_root", "separate from formal reports"),
        ("under_formal", "separate from formal reports"),
        ("existing", "already exists"),
        ("uncreated_formal_root", "separate from formal reports"),
    ],
)
def test_size_comparison_refuses_unsafe_output_before_loading_or_writing(
    tmp_path, monkeypatch, capsys, destination, reason
):
    calls = []
    _fake_backend(monkeypatch, tmp_path, calls)
    formal = tmp_path / "formal"
    report_dir = formal / YOLO_POSTPROCESS_VERSION
    occupied = tmp_path / "previous_comparison"
    if destination != "uncreated_formal_root":
        report_dir.mkdir(parents=True)
        (report_dir / "val.json").write_bytes(b"original validation report")
        (report_dir / "val_locked_plots").mkdir()
        (report_dir / "val_locked_plots" / "curve.png").write_bytes(b"original plot")
    occupied.mkdir()
    (occupied / "old.json").write_bytes(b"previous experiment")
    destinations = {
        "formal_root": formal,
        "under_formal": report_dir / "new",
        "existing": occupied,
        "uncreated_formal_root": formal,
    }
    argv = [str(SCRIPT), "--split", "val", "--imgsz", "64"]
    if destination != "omitted":
        argv.extend(["--output-dir", str(destinations[destination])])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(evaluate, "load_yolo_model", lambda *args: pytest.fail("Loaded model before rejection"))

    def snapshot():
        return {p.relative_to(tmp_path): p.read_bytes() if p.is_file() else None for p in tmp_path.rglob("*")}

    before = snapshot()
    assert evaluate.main() == 2
    assert reason in capsys.readouterr().err
    assert snapshot() == before
    assert calls == []


@pytest.mark.parametrize("comparison", [True, False], ids=["fresh-size-comparison", "configured-size"])
def test_validation_size_writes_to_its_intended_report_directory(tmp_path, monkeypatch, comparison):
    calls = []
    sizes = _fake_backend(monkeypatch, tmp_path, calls)
    formal = tmp_path / "formal" / YOLO_POSTPROCESS_VERSION / "val.json"
    new_root = tmp_path / "experiment"
    size = 64 if comparison else 32
    argv = [str(SCRIPT), "--split", "val", "--imgsz", str(size)]
    if comparison:
        formal.parent.mkdir(parents=True)
        formal.write_bytes(b"formal validation")
        argv.extend(["--output-dir", str(new_root)])
    monkeypatch.setattr(sys, "argv", argv)

    assert evaluate.main() == 0
    assert sizes == [size, size]
    if comparison:
        assert formal.read_bytes() == b"formal validation"
        report = new_root / YOLO_POSTPROCESS_VERSION / "val.json"
    else:
        report = formal
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["split"] == "val"
    assert payload["threshold_source"] == "config"
    assert payload["threshold_selection_scope"] == "config"
    assert payload["class_confidence_thresholds"] == {"car": 0.1}
