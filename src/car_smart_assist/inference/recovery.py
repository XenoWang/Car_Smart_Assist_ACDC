"""Load an explicitly selected, locally trusted three-model recovery bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from car_smart_assist.config.detection import YOLO_POSTPROCESS_VERSION, load_yolo_config
from car_smart_assist.config.policy import PolicyConfig, load_policy_config
from car_smart_assist.inference.pipeline import InferencePipeline
from car_smart_assist.perception.detection_yolo import YoloDetectionPredictor
from car_smart_assist.perception.visibility.trainer import load_visibility_config
from car_smart_assist.perception.weather_attention import load_attention_checkpoint

_FILES = (
    "visibility.yaml",
    "visibility/best.pt",
    "reports/train_history.json",
    "weather/recipe.yaml",
    "weather/best.pt",
    "weather/calibrated_thresholds.json",
    "detection/inference.yaml",
    "detection/best.pt",
    f"detection/{YOLO_POSTPROCESS_VERSION}/calibration.json",
)


def _read(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"恢复包元数据须为对象：{path}")
    return data


def _verified_profile(directory: Path) -> tuple[dict, str]:
    payload = (directory / "profile.json").read_bytes()
    profile = json.loads(payload.decode("utf-8"))
    if not isinstance(profile, dict):
        raise ValueError("恢复包清单必须是对象")
    expected = profile.get("files")
    if (
        profile.get("format_version") != 1
        or not isinstance(expected, dict)
        or set(expected) != set(_FILES)
    ):
        raise ValueError("恢复包文件清单不完整或版本不兼容")
    invalid = []
    for name in _FILES:
        path = directory / name
        if not path.is_file() or not path.resolve().is_relative_to(directory):
            invalid.append(name)
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected[name]:
                invalid.append(name)
    if invalid:
        raise ValueError(f"恢复包文件缺失或摘要不符：{', '.join(invalid)}")
    return profile, hashlib.sha256(payload).hexdigest()


def _verified_policy(directory: Path, root: Path, profile_sha256: str) -> PolicyConfig:
    lock_file = directory / "policy_lock.json"
    if not lock_file.is_file() or not lock_file.resolve().is_relative_to(directory):
        raise ValueError("恢复包缺少可信的 policy_lock.json")
    lock = _read(lock_file)
    if (
        type(lock.get("format_version")) is not int or lock["format_version"] != 1
        or lock.get("profile_sha256") != profile_sha256
    ):
        raise ValueError("策略锁版本或恢复包摘要不符")
    policy = load_policy_config(path=root / "configs/model/advisory_llm.yaml")
    if lock.get("policy_sha256") != policy.fingerprint():
        raise ValueError("项目接管策略与恢复包策略摘要不符")
    return policy


def load_recovery_pipeline(
    directory: str | Path, *, project_root: str | Path, device: str | None = None,
) -> InferencePipeline:
    """Use a complete bundle only. Never substitute a project default for a missing member."""
    root = Path(project_root).resolve()
    folder = (root / directory).resolve()
    profile, profile_sha256 = _verified_profile(folder)
    visibility = load_visibility_config(folder / "visibility.yaml")
    history = _read(folder / "reports/train_history.json")
    split = profile.get("visibility_split")
    calibration = history.get("calibration")
    if (
        not split or history.get("split_signature") != split
        or not isinstance(calibration, dict)
        or not isinstance(history.get("history"), dict)
        or history["history"].get("training_complete") is not True
        or history["history"].get("manual_stop") is not False
        or not isinstance(history.get("split_sizes"), dict)
        or history["split_sizes"].get("calib") != calibration.get("n")
        or visibility.get("require_calibration") is not True
    ):
        raise ValueError("恢复包的能见度训练、划分或校准记录不完整")

    policy = _verified_policy(folder, root, profile_sha256)
    weather = _read(folder / "weather/calibrated_thresholds.json")
    checkpoint = folder / "weather/best.pt"
    weights = load_attention_checkpoint(checkpoint)
    if (
        weather.get("checkpoint_sha256") != profile["files"]["weather/best.pt"]
        or not weather.get("split_signature")
        or weights.get("split_signature") != weather["split_signature"]
        or weights.get("epoch") != weather.get("selected_epoch")
        or weights.get("decision_thresholds") != weather.get("decision_thresholds")
    ):
        raise ValueError("恢复包天气权重与轮次、校准阈值或划分身份不符")
    del weights

    # Preserve the original recipe bytes. Resolve only the two package-local assets.
    detection = load_yolo_config(folder / "detection/inference.yaml")
    if detection.get("enabled_for_inference") is not True:
        raise ValueError("恢复包的检测路由未启用")
    selected = device if device is not None else str(visibility.get("device", "auto"))
    detection.update(
        checkpoint=str(folder / "detection/best.pt"),
        calibration_file=str(folder / "detection/calibration.json"),
        device=selected,
    )
    detector = YoloDetectionPredictor.from_config(detection, root)
    pipe = InferencePipeline.from_config(
        visibility, project_root=root, device=selected, predictor=detector,
        require_visibility=True, checkpoint=folder / "visibility/best.pt", advisory_policy=policy,
        weather_config=folder / "weather/recipe.yaml", weather_checkpoint=checkpoint,
    )
    scorer = pipe.scorer
    if (
        scorer is None or scorer.calibration is None
        or scorer.split_signature != split
        or scorer.calibration.to_dict() != calibration
        or pipe.weather_predictor is None
    ):
        raise ValueError("恢复包校准与实际加载的门控或天气模型不符")
    pipe.cfg["advisory_policy_sha256"] = policy.fingerprint()
    return pipe
