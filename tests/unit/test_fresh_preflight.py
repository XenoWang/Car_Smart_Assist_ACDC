"""Never start a trainer or touch the repository's live training artifacts."""

import sys

import pytest
import yaml

from scripts import train_pipeline, train_visibility


@pytest.mark.parametrize("key,bad", [
    ("epochs", 0), ("epochs", True), ("batch_size", -1), ("batch_size", 1.5),
])
def test_visibility_rejects_invalid_budget_before_archiving(tmp_path, monkeypatch, key, bad):
    config = tmp_path / "cfg.yaml"
    old = tmp_path / "run" / "best.pt"
    old.parent.mkdir()
    old.write_bytes(b"unchanged")
    config.write_text(yaml.safe_dump({"visibility": {"train": {
        "checkpoint_dir": str(old.parent), key: bad,
    }}}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train_visibility.py", "--fresh", "--config", str(config),
                                      "--stop-file", str(tmp_path / "stop")])
    def forbidden(*args, **kwargs):
        pytest.fail("Preflight must not archive or train")
    monkeypatch.setattr(train_visibility, "archive_visibility_checkpoints", forbidden)
    monkeypatch.setattr(train_visibility, "VisibilityTrainer", forbidden)
    assert train_visibility.main() == 2
    assert old.read_bytes() == b"unchanged"
    assert list(old.parent.iterdir()) == [old]


@pytest.mark.parametrize("option", ["--epochs", "--batch-size"])
def test_cli_overrides_checked_before_creating_directory(tmp_path, monkeypatch, option):
    config = tmp_path / "cfg.yaml"
    run = tmp_path / "missing"
    stop = tmp_path / "stop"
    config.write_text(yaml.safe_dump({"visibility": {"train": {"checkpoint_dir": str(run)}}}))
    def forbidden(*args, **kwargs):
        pytest.fail("Should stop before entering trainer")
    monkeypatch.setattr(train_visibility, "VisibilityTrainer", forbidden)
    monkeypatch.setattr(train_visibility, "archive_visibility_checkpoints", forbidden)
    monkeypatch.setattr(sys, "argv", ["train_visibility.py", "--fresh", "--config", str(config),
                                      "--stop-file", str(stop), option, "0"])
    assert train_visibility.main() == 2 and not run.exists()
    monkeypatch.setattr(sys, "argv", ["train_visibility.py", "--stop", "--config", str(config),
                                      "--stop-file", str(stop), option, "0"])
    assert train_visibility.main() == 0 and stop.is_file()


@pytest.mark.parametrize("broken", [
    "missing", "shape", "continuation", "swad", "moved", "visibility.epochs",
    "visibility.batch_size", "weather_attention.epochs", "weather_attention.batch_size",
    "yolo_detection.batch", "yolo_detection.imgsz", "yolo_detection.epochs",
])
def test_queue_bad_recipe_preserves_current_and_stop(tmp_path, monkeypatch, broken):
    monkeypatch.setattr(train_pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(train_pipeline.signal, "signal", lambda *args: None)
    def forbidden(*args, **kwargs):
        pytest.fail("No queue launch in a preflight test")
    monkeypatch.setattr(train_pipeline, "execute", forbidden)
    monkeypatch.setattr(train_pipeline.subprocess, "Popen", forbidden)
    run = tmp_path / "artifacts/training/isolated"
    work = run / "current"
    work.mkdir(parents=True)
    (work / "saved").write_bytes(b"prior")
    state = b'{"status":"COMPLETED","stages":[{"attempts":[{"child_terminal_confirmed":true}]}]}'
    (work / "state.json").write_bytes(state)
    (run / "STOP").write_bytes(b"pause")
    args = ["--fresh", "--run-dir", str(run)]
    for key, name in (("visibility", "visibility"), ("weather_attention", "weather"),
                      ("yolo_detection", "detection")):
        path = tmp_path / (name + ".yaml")
        recipe = {"train": {}}
        if broken.startswith(key + "."):
            recipe["train"][broken.split(".")[1]] = 0
        if name == "weather" and broken == "swad":
            recipe["train"]["swad"] = {"enabled": True}
        if name == "weather" and broken == "continuation":
            recipe["train"]["continuation"] = {}
        if name == "detection" and broken == "moved":
            path = work / "model.yaml"
        if name == "visibility" and broken == "shape":
            recipe = []
        if broken != "missing" or name != "detection":
            path.write_text(yaml.safe_dump({key: recipe}), encoding="utf-8")
        args.extend(["--" + name + "-config", str(path)])
    reason = {
        "missing": "detection.yaml", "shape": "Expected a visibility mapping",
        "continuation": "standard attention recipe", "swad": "standard attention recipe",
        "moved": "Source recipe would be moved",
    }.get(broken, broken.replace(".", ".train.") + " must be a positive integer")
    with pytest.raises(FileNotFoundError if broken == "missing" else ValueError, match=reason):
        train_pipeline.main(args)
    assert (work / "state.json").read_bytes() == state
    assert (run / "STOP").read_bytes() == b"pause"
    assert (work / "saved").read_bytes() == b"prior"
    assert not (run / "history").exists()
