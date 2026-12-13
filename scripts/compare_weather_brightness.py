"""Fine-tune two copies of a registered weather model with paired brightness draws."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from car_smart_assist.config.weather_attention import (  # noqa: E402
    attention_model_config, load_weather_attention_config, validate_weather_attention_config,
)
from car_smart_assist.data.weather_pyramid import (  # noqa: E402
    PyramidDataset, prepare_pyramid_splits, sample_identifier, weather_source,
)
from car_smart_assist.perception.weather import select_device  # noqa: E402
from car_smart_assist.perception.weather_attention import (  # noqa: E402
    WeatherAttention, load_attention_checkpoint, optimize_attention_inference,
)
from car_smart_assist.perception.weather_attention_training import (  # noqa: E402
    _bf16_supported, attention_probabilities, attention_sampling_weights, balanced_thresholds,
    batch_images, detailed_metrics, learning_rate_factor, save_attention_best, write_json,
)
from car_smart_assist.perception.weather_pyramid import masked_weather_loss  # noqa: E402
from car_smart_assist.perception.weather_pyramid_training import _augment, state_hash  # noqa: E402
from car_smart_assist.perception.weather_training import _save_checkpoint  # noqa: E402
from car_smart_assist.utils.stop import StopController  # noqa: E402


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"File does not match its registered SHA-256: {path}")
    return data


def load_setup(control_path, trial_path):
    specs = [json.loads(path.read_bytes()) for path in (control_path, trial_path)]
    fields = {"baseline_registry", "source_epoch", "checkpoint_sha256", "epochs", "brightness_range"}
    if any(set(spec) != fields for spec in specs):
        raise ValueError("Unexpected or missing brightness experiment fields")
    control, trial = specs
    if any(control[k] != trial[k] for k in fields - {"brightness_range"}):
        raise ValueError("Only brightness_range may differ between arms")
    if control["brightness_range"] == trial["brightness_range"]:
        raise ValueError("The two arms must use different brightness ranges")
    reg = json.loads((ROOT / control["baseline_registry"]).read_bytes())
    if (reg["selected_epoch"], reg["checkpoint_sha256"]) != (control["source_epoch"], control["checkpoint_sha256"]):
        raise ValueError("The registered baseline does not match the pinned starting point")
    recipe = ROOT / reg["reference"]["config"]
    checked_bytes(recipe, reg["config_sha256"])
    base = load_weather_attention_config(recipe)
    if control["brightness_range"] != base.train["brightness_range"]:
        raise ValueError("Control must preserve the registered brightness augmentation")
    weights = checked_bytes(ROOT / reg["reference"]["checkpoint"], reg["checkpoint_sha256"])
    payload = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
    if (payload["format_version"] != 1 or payload["epoch"] != reg["selected_epoch"]
            or payload["model_config"] != attention_model_config(base)
            or payload["decision_thresholds"] != reg["decision_thresholds"]
            or payload["split_signature"] != reg["dataset"]["split_signature"]):
        raise ValueError("Checkpoint architecture, epoch, thresholds or split identity differs")
    evidence = reg["evidence"]
    comparison = json.loads(checked_bytes(ROOT / evidence["comparison"], evidence["comparison_sha256"]))
    prior = comparison["models"]["attention_asl"]
    if prior["sha256"] != reg["checkpoint_sha256"] or prior["split_signature"] != payload["split_signature"]:
        raise ValueError("The calibration target is not from the registered model")
    target = prior["calibration"]["by_source"]["pixel_accurate"]["per_attribute"]["rain"]
    return specs, reg, base, payload["model_state"], target


def arm_config(base, spec, directory):
    train = dict(base.train)
    train.pop("comparison_epoch", None)
    train.update(epochs=spec["epochs"], schedule_epochs=spec["epochs"], brightness_range=spec["brightness_range"])
    cfg = replace(base, train=train, checkpoint_root=str(directory), report_dir=str(directory),
                  report_file=str(directory / "REPORT.md"))
    validate_weather_attention_config(cfg)
    return cfg


def registered_datasets(cfg, reg):
    splits, info = prepare_pyramid_splits(cfg, ROOT)
    evidence = reg["evidence"]
    archive = json.loads(checked_bytes(ROOT / evidence["archive_manifest"], evidence["archive_manifest_sha256"]))
    digest = archive["members"]["data/split_manifest.json"]["sha256"]
    checked_bytes(ROOT / reg["dataset"]["split_manifest"], digest)
    checked_bytes(Path(info["manifest"]), digest)
    if info["signature"] != reg["dataset"]["split_signature"]:
        raise ValueError("The project split has changed")
    return {name: PyramidDataset(splits[name], cfg, ROOT / cfg.data["cache_dir"])
            for name in ("train", "validation", "calibration")}


def train_epoch(model, cfg, data, device, order, epoch, optimizer, scaler, dtype):
    model.set_training_epoch(epoch)
    model.train()
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * learning_rate_factor(epoch, cfg)
    updates = 0
    for offset in range(0, len(order), cfg.train["batch_size"]):
        indices = order[offset:offset + cfg.train["batch_size"]]
        pixels = _augment(batch_images(data, indices, device, cfg), cfg.train)
        labels = torch.from_numpy(data.targets[indices]).to(device)
        mask = torch.from_numpy(data.mask[indices]).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=cfg.train["amp"], dtype=dtype):
            loss = masked_weather_loss(model(pixels), labels, mask, "asl", cfg)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at epoch {epoch}, offset {offset}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train["gradient_clip"], error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        updates += 1
    return updates


def operating_point(data, probs, cfg, threshold):
    rain = cfg.attributes.index("rain")
    groups = {}
    for i, sample in enumerate(data.samples):
        if not data.mask[i, rain]:
            continue
        source = weather_source(sample)
        keys = [source]
        if source == "pixel_accurate":
            light, condition = sample.stratum.split(":")
            weather = condition.rstrip("0123456789")
            keys.append(f"{source}/{light}/{weather}")
        positive = bool(data.targets[i, rain])
        predicted = float(probs[i, rain]) >= threshold
        event = ("tp" if predicted else "fn") if positive else ("fp" if predicted else "tn")
        for key in keys:
            counts = groups.setdefault(key, dict(tp=0, fp=0, fn=0, tn=0))
            counts[event] += 1
    return {"threshold": threshold, "counts": groups}


def evaluate_best(cfg, datasets, model, directory, reg, target, stop):
    best_path = directory / "best.pt"
    best = load_attention_checkpoint(best_path)
    model.load_state_dict(best["model_state"], strict=True)
    inference = optimize_attention_inference(model)
    device = next(inference.parameters()).device
    cal = datasets["calibration"]
    val = datasets["validation"]
    stop.require_running()
    cal_scores = attention_probabilities(inference, cal, cfg, device)
    thresholds, _ = balanced_thresholds(cal, cal_scores, cfg)
    rain = cfg.attributes.index("rain")
    positive = [float(cal_scores[i, rain]) for i, sample in enumerate(cal.samples)
                if weather_source(sample) == "pixel_accurate" and cal.mask[i, rain] and cal.targets[i, rain]]
    hits = target["tp"]
    if len(positive) != target["known_positive"] or not 0 < hits <= len(positive):
        raise ValueError("Calibration rain-positive population or target is invalid")
    matched = sorted(positive, reverse=True)[hits - 1]
    stop.require_running()
    val_scores = attention_probabilities(inference, val, cfg, device)
    metrics = detailed_metrics(val, val_scores, cfg, thresholds)
    with (directory / "scores.csv").open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["split", "sample", "source", "group", "context", "rain_known", "rain_label",
                         *[f"p_{name}" for name in cfg.attributes]])
        for split, data, scores in (("calibration", cal, cal_scores), ("validation", val, val_scores)):
            for i, sample in enumerate(data.samples):
                writer.writerow([split, sample_identifier(sample), weather_source(sample), sample.group,
                                 sample.stratum, int(data.mask[i, rain]), int(data.targets[i, rain]),
                                 *map(float, scores[i])])
    best.update(calibration_signature=cal.signature, decision_thresholds=thresholds)
    _save_checkpoint(best, best_path)
    return {"best_epoch": best["epoch"], "selection_score": best["selection"]["score"],
            "decision_thresholds": thresholds, "validation": metrics,
            "calibration_matched": operating_point(cal, cal_scores, cfg, matched),
            "validation_matched": operating_point(val, val_scores, cfg, matched),
            "validation_fixed": operating_point(val, val_scores, cfg, reg["decision_thresholds"]["rain"])}


def fit_arm(cfg, datasets, state, reg, target, directory, device, stop):
    stop.require_running()
    directory.mkdir()
    write_json(directory / "resolved_config.json", asdict(cfg), root=ROOT)
    seed = cfg.data["seed"]
    torch.manual_seed(seed)
    model = WeatherAttention(cfg)
    model.load_state_dict(state, strict=True)
    if any(not torch.equal(value, state[name]) for name, value in model.state_dict().items()):
        raise ValueError("Loaded model tensors differ from the complete registered checkpoint")
    model.to(device)
    if cfg.train["channels_last"]:
        model.to(memory_format=torch.channels_last)
    initial = state_hash(model)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "base_lr": cfg.train["backbone_learning_rate"]},
        {"params": [p for name, p in model.named_parameters() if not name.startswith("backbone.")],
         "base_lr": cfg.train["learning_rate"]},
    ], lr=cfg.train["learning_rate"], weight_decay=cfg.train["weight_decay"])
    dtype = torch.bfloat16 if _bf16_supported(device) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.train["amp"] and dtype == torch.float16)
    data = datasets["train"]
    sampling = attention_sampling_weights(data, cfg)
    generator = torch.Generator().manual_seed(seed)
    history = []
    best_score = -1.0
    for epoch in range(1, cfg.train["epochs"] + 1):
        stop.require_running()
        order = torch.multinomial(sampling, len(data), replacement=True, generator=generator).numpy()
        rng = torch.cuda.get_rng_state(device)
        updates = train_epoch(model, cfg, data, device, order, epoch, optimizer, scaler, dtype)
        val_scores = attention_probabilities(model, datasets["validation"], cfg, device)
        _, selection = balanced_thresholds(datasets["validation"], val_scores, cfg)
        history.append({"epoch": epoch, "updates": updates, "score": selection["score"],
                        "sampling_sha256": hashlib.sha256(order.tobytes()).hexdigest(),
                        "augmentation_rng_sha256": hashlib.sha256(rng.numpy().tobytes()).hexdigest()})
        snapshot = {"format_version": 1, "model_config": attention_model_config(cfg),
                    "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "epoch": epoch, "selection": selection, "split_signature": reg["dataset"]["split_signature"],
                    "initial_model_sha256": initial, "source_checkpoint_sha256": reg["checkpoint_sha256"]}
        if selection["score"] > best_score + 1e-12:
            best_score = selection["score"]
            save_attention_best(snapshot, directory / "best.pt")
        _save_checkpoint({**snapshot, "optimizer_state": optimizer.state_dict(), "scaler_state": scaler.state_dict(),
                          "sampler_state": generator.get_state(), "cuda_rng": torch.cuda.get_rng_state(device),
                          "torch_rng": torch.get_rng_state(), "history": history, "best_score": best_score,
                          "manual_stop": stop.requested}, directory / "last.pt")
        write_json(directory / "history.json", history, root=ROOT)
        print(f"{directory.name} epoch {epoch}/{cfg.train['epochs']}, validation score {selection['score']:.6f}", flush=True)
        stop.require_running()
    report = evaluate_best(cfg, datasets, model, directory, reg, target, stop)
    report.update(initial_model_sha256=initial, history=history)
    write_json(directory / "result.json", report, root=ROOT)
    return report


def run_pair(control, trial, run_dir, stop):
    stop.require_running()
    specs, reg, base, state, target = load_setup(control, trial)
    device = select_device(base.device)
    if str(device) != "cuda:0":
        raise ValueError("This paired experiment requires its registered cuda:0 device")
    configs = {arm: arm_config(base, spec, run_dir / arm)
               for arm, spec in zip(("control", "trial"), specs, strict=True)}
    stop.require_running()
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "inputs.json", {"control": specs[0], "trial": specs[1],
               "source_checkpoint_sha256": reg["checkpoint_sha256"], "split_signature": reg["dataset"]["split_signature"],
               "baseline_thresholds": reg["decision_thresholds"], "calibration_target_hits": target["tp"]}, root=ROOT)
    datasets = registered_datasets(base, reg)
    reports = {}
    with torch.cuda.device(device), torch.random.fork_rng(devices=[device.index]):
        for arm, cfg in configs.items():
            reports[arm] = fit_arm(cfg, datasets, state, reg, target, run_dir / arm, device, stop)
    left, right = reports["control"], reports["trial"]
    if left["initial_model_sha256"] != right["initial_model_sha256"]:
        raise RuntimeError("The arms did not start with identical complete model states")
    for a, b in zip(left["history"], right["history"], strict=True):
        if any(a[k] != b[k] for k in ("epoch", "updates", "sampling_sha256", "augmentation_rng_sha256")):
            raise RuntimeError(f"Unpaired samples, draws or updates at epoch {a['epoch']}")
    stop.require_running()
    write_json(run_dir / "comparison.json", {arm: {k: v for k, v in r.items() if k != "history"}
                                              for arm, r in reports.items()}, root=ROOT)
    print(f"Paired brightness results: {run_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=ROOT / "configs/experiments/weather_brightness_control.json")
    parser.add_argument("--trial", type=Path, default=ROOT / "configs/experiments/weather_brightness_trial.json")
    parser.add_argument("--run-dir", type=Path, required=True, help="Fresh directory beneath artifacts/reports")
    parser.add_argument("--stop", action="store_true", help="Request a stop at the end of the active epoch")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    parent = (ROOT / "artifacts/reports").resolve()
    if parent not in run_dir.parents:
        parser.error("--run-dir must be beneath artifacts/reports")
    with StopController(default_directory=run_dir) as stop:
        if args.stop:
            if not (run_dir / "inputs.json").is_file():
                parser.error("No paired experiment at this run directory")
            stop.request_stop_file()
        else:
            run_pair(args.control, args.trial, run_dir, stop)


if __name__ == "__main__":
    main()
