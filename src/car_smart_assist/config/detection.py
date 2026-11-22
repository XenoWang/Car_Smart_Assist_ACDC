"""独立的 YOLO 模型/训练配置；参数放在 configs/model。"""

from __future__ import annotations

import math
from numbers import Real
from pathlib import Path
from typing import Any

import torch
import yaml


# 固定的标准 detect 后处理合同；不是新增的调参入口。
YOLO_POSTPROCESS_VERSION = "best_class_threshold_v1"
YOLO_CALIBRATION_SCHEMA_VERSION = 2
YOLO_LOCKED_MODE = "locked"
YOLO_PROPOSAL_MODE = "proposal_sweep"
YOLO_AP_MODE = "ap_sweep"
YOLO_SWEEP_CONFIDENCE = 0.001
YOLO_MAX_NMS = 30000
YOLO_MAX_WH = 7680
YOLO_AGNOSTIC_NMS = False


def normalize_classification_loss(value=None):
    """Canonical training recipe; the omitted/legacy path remains plain BCE."""
    if value is None:
        return {"mode": "bce"}
    if not isinstance(value, dict):
        raise ValueError("classification_loss must be a mapping or null")
    unknown = set(value) - {"mode", "alpha", "gamma"}
    if unknown:
        raise ValueError("Unknown classification_loss keys: " + ", ".join(sorted(map(str, unknown))))
    mode = value.get("mode", "bce")
    if not isinstance(mode, str) or mode not in {"bce", "obstacle_vfl"}:
        raise ValueError("classification_loss.mode must be bce or obstacle_vfl")
    if mode == "bce":
        if set(value) - {"mode"}:
            raise ValueError("classification_loss alpha/gamma are only supported for obstacle_vfl")
        return {"mode": "bce"}
    recipe = {"mode": "obstacle_vfl"}
    for name, default in (("alpha", 0.75), ("gamma", 2.0)):
        number = value.get(name, default)
        if isinstance(number, bool) or not isinstance(number, Real) or not math.isfinite(number) or number < 0:
            raise ValueError(f"classification_loss.{name} must be a finite nonnegative number")
        recipe[name] = float(number)
    return recipe


def tiny_obstacle_settings(cfg):
    entry = cfg.get("tiny_obstacle")
    if entry is None:
        return None
    if not isinstance(entry, dict) or set(entry) != {"fp_per_image"}:
        raise ValueError("tiny_obstacle requires only fp_per_image")
    budget = entry["fp_per_image"]
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not math.isfinite(budget) or budget < 0:
        raise ValueError("fp_per_image must be finite and nonnegative")
    return {"version": "tiny_obstacle_score_greedy_v1", "fp_per_image": float(budget),
            "tiny_area": 256, "iou": 0.5, "selection": "tiny_obstacle_ap50_score_greedy_v1"}


def tiny_calibration_contract(cfg):
    settings = tiny_obstacle_settings(cfg)
    return {"version": 1, "fp_per_image": settings["fp_per_image"], "tiny_area": 256, "iou": .5,
            "matching": "score_greedy", "threshold_rule": "max_tiny_recall_min_fp_high_threshold"} if settings else None


def validate_classification_checkpoint(model, cfg):
    expected = normalize_classification_loss(cfg.get("classification_loss"))
    actual = normalize_classification_loss(getattr(model, "joint_classification_loss", None))
    if actual != expected:
        raise ValueError("Detection checkpoint classification recipe differs from configuration")


def yolo_model_selection_contract(cfg, manifest):
    """选best的AP口径；部署操作点阈值不参与扫分。"""
    inference = cfg["inference"]
    joint = bool(manifest.get("joint_supervision"))
    recipe = normalize_classification_loss(cfg.get("classification_loss"))
    tiny = tiny_obstacle_settings(cfg)
    if (tiny or recipe["mode"] != "bce") and not joint:
        raise ValueError("Obstacle experiments require joint ROI supervision")
    if recipe["mode"] != "bce" and (manifest["known_class_count"] != 8 or
            [c["name"] for c in manifest["classes"]][8:] != ["road_obstacle"]):
        raise ValueError("Obstacle VFL requires road_obstacle at index 8 in a nine-class dataset")
    return {
        **({"training_classification_loss": recipe} if recipe["mode"] != "bce" else {}),
        **({"tiny_obstacle": tiny} if tiny else {}),
        "schema_version": 1,
        "postprocess_version": YOLO_POSTPROCESS_VERSION,
        "ap_mode": YOLO_AP_MODE,
        "sweep_confidence": YOLO_SWEEP_CONFIDENCE,
        "imgsz": inference["imgsz"],
        "nms_iou": inference["iou"],
        "max_det": inference["max_det"],
        "max_nms": YOLO_MAX_NMS,
        "max_wh": YOLO_MAX_WH,
        "agnostic_nms": YOLO_AGNOSTIC_NMS,
        "class_selection": "original_best_class_only",
        "threshold_comparison": ">=",
        "task": "detect",
        "fitness": "tiny_obstacle/ap50" if tiny else "0.1*mAP50+0.9*mAP50_95",
        "joint_selection": {
            "known_class_count": manifest["known_class_count"],
            "source_weights": dict(manifest["source_weights"]),
            "valid_roi_ids": list(manifest["valid_roi_ids"]),
            "foreground_exclusive": cfg.get("joint_foreground_exclusive", True),
        } if joint else None,
    }


def yolo_selection_validator_args(contract):
    return {
        "imgsz": contract["imgsz"],
        "iou": contract["nms_iou"],
        "max_det": contract["max_det"],
        "conf": contract["sweep_confidence"],
        "agnostic_nms": contract["agnostic_nms"],
        "single_cls": False,
        "task": contract["task"],
    }


def validate_joint_dataset_options(options):
    """联合监督仅支持完整多类数据集，未支持的非默认参数不得被静默忽略。"""
    for name, default in (
        ("fraction", 1.0), ("classes", None), ("cache", False), ("single_cls", False),
    ):
        if options.get(name, default) != default:
            raise ValueError(f"JointDataset requires {name}={default!r}; non-default settings are unsupported")


def load_yolo_config(path: Path) -> dict[str, Any]:
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))["yolo_detection"]
        if "classification_loss" in cfg:
            cfg["classification_loss"] = normalize_classification_loss(cfg["classification_loss"])
        tiny_obstacle_settings(cfg)
        train = cfg["train"]
        for name in ("epochs", "seed", "imgsz", "batch", "workers", "patience"):
            if type(train[name]) is not int or train[name] < 0:
                raise ValueError(f"YOLO {name} must be a non-negative integer")
        if min(train["epochs"], train["imgsz"], train["batch"]) == 0:
            raise ValueError("YOLO epochs/imgsz/batch must be positive")
        if not isinstance(train["deterministic"], bool):
            raise ValueError("YOLO deterministic must be boolean")
        for name in ("enabled_for_inference", "joint_foreground_exclusive", "evaluation_matches_prediction"):
            if name in cfg and not isinstance(cfg[name], bool):
                raise ValueError(f"YOLO {name} must be boolean")
        extra = train.get("resume_extra_epochs")
        if extra is not None and (type(extra) is not int or extra <= 0):
            raise ValueError("YOLO resume_extra_epochs must be null or a positive integer")
        inference = cfg["inference"]
        for name in ("imgsz", "max_det"):
            if type(inference[name]) is not int or inference[name] <= 0:
                raise ValueError(f"YOLO inference {name} must be a positive integer")
        for name in ("confidence", "iou"):
            value = inference[name]
            if isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"YOLO inference {name} must be in (0, 1]")
        return cfg
    except (KeyError, TypeError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid YOLO configuration {path}: {exc}") from exc


def resolve_yolo_device(requested: str) -> str:
    if not isinstance(requested, str) or not requested.strip():
        raise ValueError("YOLO device must be a nonempty auto/cpu/cuda:N string")
    if requested == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if requested == "cpu":
        return "cpu"
    try:
        device = torch.device(requested)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Invalid YOLO device: {requested!r}; use auto, cpu or cuda:N") from exc
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError(f"YOLO CUDA device is unavailable: {requested}")
    index = device.index or 0
    if index >= torch.cuda.device_count():
        raise ValueError(f"YOLO CUDA device is unavailable: {requested}")
    return str(index)
