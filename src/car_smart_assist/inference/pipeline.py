"端到端推理管线：图像 -> 门控 -> 感知 -> 司机提示。"

from __future__ import annotations

import logging
import time
from copy import deepcopy
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from PIL import Image

if TYPE_CHECKING:
    from car_smart_assist.config.policy import PolicyConfig
    from car_smart_assist.perception.weather_attention import WeatherAttentionPredictor

from car_smart_assist.advisory.generator import AdvisoryGenerator
from car_smart_assist.advisory.schema import AdvisoryResult, PerceptionResult
from car_smart_assist.config.visibility import MODEL_DEFAULTS, validate_input_size
from car_smart_assist.config.weather import load_weather_config
from car_smart_assist.data.image_input import ImageFrame, ImageInput, to_rgb_uint8
from car_smart_assist.perception.geometry.evidence import GeometrySource, attach_geometry
from car_smart_assist.perception.visibility.gate import (
    VisibilityGate,
    VisibilityLevel,
    VisibilityVerdict,
)
from car_smart_assist.perception.visibility.scorer import VisibilityScorer
from car_smart_assist.perception.weather import (
    WeatherPrediction,
    WeatherPredictor,
    select_device,
)
from car_smart_assist.perception.weather_pyramid import WeatherPyramidPredictor

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """一帧的完整管线输出。"""

    visibility: VisibilityVerdict | None = None
    perception: PerceptionResult | None = None
    advisory: AdvisoryResult | None = None
    weather: WeatherPrediction | None = None
    # 天气模块给司机的单独提醒；不参与 should_takeover 计算。
    weather_warning: str | None = None
    # 各阶段耗时（毫秒）。分开计是因为三者的优化手段完全不同，
    # 只给一个总耗时说明不了问题。
    timings_ms: dict[str, float] = field(default_factory=dict)
    # 记录跳过或失败的阶段。空字典只表示本次没有记录跳过项。
    skipped: dict[str, str] = field(default_factory=dict)
    geometry: dict[str, Any] | None = None

    @property
    def blocked(self) -> bool:
        """管线是否因为能见度不足阻断了感知。"""
        return self.visibility is not None and self.visibility.level is VisibilityLevel.BLIND

    def to_dict(self) -> dict[str, Any]:
        return {
            "visibility": self.visibility.to_dict() if self.visibility else None,
            "weather": self.weather.to_dict() if self.weather else None,
            "weather_warning": self.weather_warning,
            "perception": self.perception.to_dict() if self.perception else None,
            "advisory": self.advisory.to_dict() if self.advisory else None,
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
            "skipped": dict(self.skipped),
            "blocked": self.blocked,
            **({"geometry": deepcopy(self.geometry)} if self.geometry is not None else {}),
        }


def _to_array(image: ImageInput) -> np.ndarray:
    """统一摄像头帧、数组或编码图像，返回独立的 RGB uint8 图像。"""
    return to_rgb_uint8(image)


class InferencePipeline:
    """端到端推理管线。

    Args:
        scorer: 能见度打分器。为 None 就跳过门控（**不推荐**，见 from_config）
        gate: 判定器
        generator: Stage 2 建议生成器
        predictor: Stage 1 感知模型封装。为 None 表示感知阶段还没接入，
            管线会把它记进 skipped，而不是假装跑过
        gate_input_size: 门控的输入尺寸，必须与 AE 训练时一致
        cfg: 完整配置，供各阶段读取自己的参数
    """

    def __init__(
        self,
        scorer: VisibilityScorer | None = None,
        gate: VisibilityGate | None = None,
        generator: AdvisoryGenerator | None = None,
        predictor: Any | None = None,
        gate_input_size: tuple[int, int] = MODEL_DEFAULTS["input_size"],
        cfg: dict[str, Any] | None = None,
        weather_predictor: WeatherPredictor
        | WeatherPyramidPredictor
        | WeatherAttentionPredictor
        | None = None,
        predictor_unavailable_reason: str | None = None,
    ) -> None:
        self.scorer = scorer
        self.gate = gate or VisibilityGate()
        self.generator = generator or AdvisoryGenerator()
        self.predictor = predictor
        self.predictor_unavailable_reason = predictor_unavailable_reason
        self.weather_predictor = weather_predictor
        self.gate_input_size = tuple(gate_input_size)
        self.cfg = cfg or {}

        if self.scorer is None:
            logger.warning(
                "管线未接入能见度门控 —— 这一帧不会经过任何能见度判断。安全网失效，仅应用于调试。"
            )

    # --- 构建 ---

    @classmethod
    def from_config(
        cls,
        visibility_cfg: dict[str, Any],
        project_root: str | Path = ".",
        checkpoint: str | Path | None = None,
        device: str | None = None,
        advisory_cfg: dict[str, Any] | None = None,
        predictor: Any | None = None,
        require_visibility: bool = True,
        weather_checkpoint: str | Path | None = None,
        weather_config: str | Path | None = None,
        weather_loss: str = "focal",
        *, advisory_policy: PolicyConfig | None = None,
    ) -> InferencePipeline:
        """按配置构建管线。

        Args:
            device: 显式覆盖本次构建的所有模型设备；None 保留各模型配置。
            require_visibility: 为 True（默认）时，门控 checkpoint 不存在就报错。
                改成 False 会得到一条**没有安全网**的管线 —— 只在调试时用，
                因为「看不见却不出声」正是这套系统最不能接受的失败模式。
        """
        root = Path(project_root)
        if device is not None:
            try:
                selected_device = select_device(str(device).strip().lower())
            except (TypeError, RuntimeError) as exc:
                raise ValueError(f"设备无效：{device!r}；请使用 auto/cpu/cuda:N") from exc
            if selected_device.type == "cuda" and selected_device.index is None:
                selected_device = torch.device("cuda", torch.cuda.current_device())
            device = "cpu" if selected_device.type == "cpu" else str(selected_device)
        tcfg = visibility_cfg.get("train", {})
        model_cfg = visibility_cfg.get("model", {})
        size = tuple(model_cfg.get("input_size", MODEL_DEFAULTS["input_size"]))

        ckpt = (
            Path(checkpoint)
            if checkpoint is not None
            else root / tcfg.get("checkpoint_dir", "artifacts/checkpoints/visibility") / "best.pt"
        )
        if checkpoint is not None and not ckpt.is_absolute():
            ckpt = root / ckpt

        scorer: VisibilityScorer | None = None
        if ckpt.exists():
            from car_smart_assist.perception.visibility.trainer import resolve_device

            scorer = VisibilityScorer.from_checkpoint(
                ckpt,
                device=resolve_device(device or str(visibility_cfg.get("device", "auto"))),
                cfg=model_cfg,
                scoring_cfg=visibility_cfg.get("scoring"),
            )
            size = scorer.input_size
            logger.info("能见度门控已接入: %s", ckpt)
        elif require_visibility:
            raise FileNotFoundError(
                f"能见度门控 checkpoint 不存在: {ckpt}\n"
                "这套管线把门控当作安全网，缺了它就不是完整的系统。\n"
                "  先训练: python scripts/train_visibility.py\n"
                "  或显式关闭: InferencePipeline.from_config(..., require_visibility=False)\n"
                "  后者会得到一条没有能见度判断的管线，只应用于调试。"
            )
        else:
            logger.warning("未找到门控 checkpoint（%s），管线将不带能见度判断运行", ckpt)

        validate_input_size(visibility_cfg.get("data", {}), size)

        weather_predictor = None
        default_route = root / "configs/model/weather_default.yaml"
        if weather_config is None and default_route.is_file():
            import yaml

            try:
                route = yaml.safe_load(default_route.read_text(encoding="utf-8"))["weather_default"]
                if (
                    not isinstance(route, dict)
                    or set(route) != {"config", "checkpoint"}
                    or any(not isinstance(value, str) or not value for value in route.values())
                ):
                    raise ValueError("需要 config 和 checkpoint 两条路径")
                weather_config = route["config"]
                if weather_checkpoint is None:
                    weather_checkpoint = route["checkpoint"]
            except (KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
                raise ValueError(f"默认天气路由无效：{exc}") from exc
        weather_config_path = root / "configs/model/weather_classifier.yaml"
        if weather_config is not None:
            import yaml

            from car_smart_assist.config.weather_attention import load_weather_attention_config
            from car_smart_assist.config.weather_pyramid import load_weather_pyramid_config
            from car_smart_assist.perception.weather_attention import WeatherAttentionPredictor

            if weather_loss not in ("focal", "asl"):
                raise ValueError("新天气候选只能选择 focal 或 asl")
            weather_config_path = Path(weather_config)
            if not weather_config_path.is_absolute():
                weather_config_path = root / weather_config_path
            weather_values = yaml.safe_load(weather_config_path.read_text(encoding="utf-8"))
            attention_selected = "weather_attention" in weather_values
            if attention_selected:
                candidate_cfg = load_weather_attention_config(weather_config_path)
                default_weather_ckpt = Path(candidate_cfg.checkpoint_root) / "best.pt"
            else:
                candidate_cfg = load_weather_pyramid_config(weather_config_path)
                default_weather_ckpt = (
                    Path(candidate_cfg.checkpoint_root) / weather_loss / "best.pt"
                )
            weather_ckpt = Path(weather_checkpoint) if weather_checkpoint else default_weather_ckpt
            if not weather_ckpt.is_absolute():
                weather_ckpt = root / weather_ckpt
            if not weather_ckpt.is_file():
                raise FileNotFoundError(f"天气权重不存在: {weather_ckpt}")
            candidate_predictor = (
                WeatherAttentionPredictor if attention_selected else WeatherPyramidPredictor
            )
            weather_predictor = candidate_predictor.from_checkpoint(
                weather_ckpt, candidate_cfg, device
            )
            logger.info("天气候选已接入: %s", weather_ckpt)
        elif weather_config_path.is_file():
            weather_cfg = load_weather_config(weather_config_path)
            weather_ckpt = (
                Path(weather_checkpoint) if weather_checkpoint else Path(weather_cfg.checkpoint)
            )
            if not weather_ckpt.is_absolute():
                weather_ckpt = root / weather_ckpt
            if weather_ckpt.is_file():
                weather_predictor = WeatherPredictor.from_checkpoint(
                    weather_ckpt, weather_cfg, device
                )
                logger.info("天气小模型已接入: %s", weather_ckpt)
        elif weather_checkpoint is not None:
            raise FileNotFoundError(f"天气模型配置不存在: {weather_config_path}")

        detection_paths = (
            root / "configs/model/yolo_detection.yaml",
            root / "configs/model/yolo_acdc_baseline.yaml",
        )
        predictor_unavailable_reason = None
        for detection_config_path in detection_paths:
            if predictor is not None or not detection_config_path.is_file():
                continue
            from car_smart_assist.config.detection import load_yolo_config
            from car_smart_assist.perception.detection_yolo import YoloDetectionPredictor

            detection_cfg = load_yolo_config(detection_config_path)
            if device is not None:
                detection_cfg = {**detection_cfg, "device": device}
            if not detection_cfg.get("enabled_for_inference", True):
                predictor_unavailable_reason = f"目标检测路由已禁用：{detection_config_path}"
                break
            detection_checkpoint = root / detection_cfg["checkpoint"]
            if not detection_checkpoint.is_file():
                predictor_unavailable_reason = f"目标检测路由权重不存在：{detection_checkpoint}"
                break
            try:
                predictor = YoloDetectionPredictor.from_config(detection_cfg, root)
            except Exception as exc:  # noqa: BLE001
                logger.exception("YOLO 目标检测未能接入")
                predictor_unavailable_reason = (
                    f"目标检测不可用: {type(exc).__name__}: {exc}"
                )
                # 当前检测路由失败不能静默换成另一个模型绕过校准。
                break
            logger.info("YOLO 目标检测已接入: %s", detection_checkpoint)
            break

        return cls(
            scorer=scorer,
            gate=VisibilityGate.from_config(visibility_cfg),
            generator=AdvisoryGenerator(
                advisory_cfg,
                policy_config=advisory_policy,
                # Bind the root now. Policy loading stays lazy and cannot affect BLIND handling.
                policy_path=None if advisory_policy is not None else root.resolve() / "configs/model/advisory_llm.yaml",
            ),
            predictor=predictor,
            predictor_unavailable_reason=predictor_unavailable_reason,
            weather_predictor=weather_predictor,
            gate_input_size=size,
            cfg={"visibility": visibility_cfg, "advisory": advisory_cfg or {}},
        )

    # --- 内部阶段 ---

    def _resize_for_gate(self, img: np.ndarray) -> np.ndarray:
        """缩放到门控输入尺寸。

        用 BILINEAR 而非 LANCZOS：与训练时的缓存构建保持一致。
        两者不一致会让输入的空间频率分布出现系统性差异，
        而高频能量正是判「糊没糊」的关键量 —— 这类不一致不会报错，
        只会让分数整体漂移。
        """
        h, w = self.gate_input_size
        if img.shape[0] == h and img.shape[1] == w:
            return img
        return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR), dtype=np.uint8)

    def _run_gate(self, images: Sequence[np.ndarray]) -> list[VisibilityVerdict]:
        if self.scorer is None:
            return []
        small = [self._resize_for_gate(im) for im in images]
        scores = self.scorer.score_arrays(small)
        if len(scores) != len(images):
            raise RuntimeError(
                f"门控评分数量不匹配：输入 {len(images)} 帧，得到 {len(scores)} 个分数"
            )
        verdicts = list(self.gate.judge_many(scores))
        if len(verdicts) != len(images):
            raise RuntimeError(
                f"门控判定数量不匹配：输入 {len(images)} 帧，得到 {len(verdicts)} 个判定"
            )
        # Validate the complete batch before exposing any decision to perception.
        if any(not isinstance(v, VisibilityVerdict) or not isinstance(v.level, VisibilityLevel)
               for v in verdicts):
            raise ValueError("能见度门控返回了无效判定或等级")
        return verdicts

    # --- 主流程 ---

    def run(
        self, image: ImageInput, *, geometry_source: GeometrySource | None = None,
    ) -> PipelineResult:
        """单帧推理。外部几何来源只在本次调用中生效。"""
        if geometry_source is None:
            return self.run_batch([image])[0]
        return self.run_batch([image], geometry_source=geometry_source)[0]

    def run_batch(
        self, images: Sequence[ImageInput], *, geometry_source: GeometrySource | None = None,
    ) -> list[PipelineResult]:
        """批量推理。门控阶段真正批量执行；感知阶段按 predictor 的接口走。"""
        if isinstance(images, np.ndarray) and images.ndim != 4:
            raise ValueError("run_batch 的数组输入必须为 (N,H,W,C)；单张图像请使用 run(image)")
        if isinstance(images, (str, Path, Image.Image, ImageFrame, bytes, bytearray, memoryview)):
            raise TypeError("run_batch 需要图像序列；单张图像请使用 run(image)")
        if len(images) == 0:
            return []
        results = [PipelineResult() for _ in images]
        arrays: list[np.ndarray] = []
        valid_results: list[PipelineResult] = []
        valid_inputs: list[ImageInput] = []
        for image, result in zip(images, results, strict=True):
            try:
                array = _to_array(image)
            except Exception as exc:  # noqa: BLE001
                logger.warning("图像输入不可用: %s: %s", type(exc).__name__, exc)
                result.skipped["input"] = f"图像输入不可用: {type(exc).__name__}: {exc}"
                continue
            arrays.append(array)
            valid_results.append(result)
            valid_inputs.append(image)

        # --- ① 门控 ---
        t0 = time.perf_counter()
        try:
            verdicts = self._run_gate(arrays) if arrays else []
        except Exception as exc:  # noqa: BLE001
            # 门控失败不能当成「可见」；记下故障，在建议阶段请求接管。
            logger.exception("能见度门控失败")
            verdicts = []
            for r in valid_results:
                r.skipped["gate"] = f"门控运行失败: {type(exc).__name__}: {exc}"
        gate_ms = (time.perf_counter() - t0) * 1000.0
        if self.scorer is not None:
            for r in valid_results:
                r.timings_ms["gate"] = gate_ms / max(len(arrays), 1)
        if verdicts:
            for r, v in zip(valid_results, verdicts, strict=True):
                r.visibility = v
        if self.scorer is None:
            for r in valid_results:
                r.skipped["gate"] = "未接入能见度门控（scorer 为 None）"
        elif not verdicts:
            for r in valid_results:
                r.skipped.setdefault("gate", "门控未产出结果")

        # --- ② 感知（只对没被阻断的帧）---
        for image, array, r in zip(valid_inputs, arrays, valid_results, strict=True):
            if self.scorer is not None and "gate" in r.skipped:
                r.skipped["perception"] = "能见度门控失败，已跳过感知"
                continue
            if r.blocked:
                r.skipped["perception"] = "能见度判定为 BLIND，感知结果不可信，已跳过"
                r.skipped["advisory_perception_path"] = "同上"
                continue

            if self.weather_predictor is not None:
                weather_started = time.perf_counter()
                try:
                    weather = self.weather_predictor.predict(array)
                    if not isinstance(weather, WeatherPrediction):
                        raise TypeError("weather_predictor.predict() 必须返回 WeatherPrediction")
                    # Finish validation and warning generation before publishing
                    # either field; predictors may reuse their mutable dictionaries.
                    weather = weather.snapshot()
                    warning = weather.warning
                    r.weather = weather
                    r.weather_warning = warning
                except Exception as exc:  # noqa: BLE001
                    logger.exception("天气识别失败")
                    r.skipped["weather"] = f"天气识别异常: {type(exc).__name__}: {exc}"
                r.timings_ms["weather"] = (time.perf_counter() - weather_started) * 1000.0

            if self.predictor is None:
                r.skipped["perception"] = (
                    self.predictor_unavailable_reason
                    or "目标检测权重或感知 predictor 尚未接入"
                )
                continue

            t1 = time.perf_counter()
            try:
                # 注意：传**原始分辨率**的图，不是门控用的降采样图。
                # 检测框和单目测距都依赖原始像素尺度。
                perception = self.predictor.predict(array)
                if not isinstance(perception, PerceptionResult):
                    raise TypeError(
                        "predictor.predict() 必须返回 PerceptionResult，"
                        f"实际为 {type(perception).__name__}"
                    )
                perception = deepcopy(perception)
                if r.visibility is not None:
                    perception.visibility_level = r.visibility.level.value
                    perception.visibility_confidence_multiplier = r.visibility.confidence_multiplier
                    perception.visibility_reasons = list(r.visibility.triggered)
                elif self.scorer is None:
                    # 调试模式保留感知证据，但不能让predictor自行声明能见度可靠。
                    perception.visibility_level = "unknown"
                    perception.visibility_reasons = ["未接入能见度门控"]
                if r.weather is not None:
                    perception.weather_attributes = r.weather.attributes
                    perception.weather_probabilities = dict(r.weather.probabilities)
                r.perception = perception
                if not perception.road_obstacle_detection_available:
                    r.skipped["road_obstacle_detection"] = (
                        "道路障碍分支未训练；常规目标检测无法排除掉落货物等未知障碍"
                    )
            except Exception as exc:  # noqa: BLE001
                # 感知失败不能让整条管线失声 —— 记下来，后面走降级文案
                logger.exception("感知阶段失败")
                r.skipped["perception"] = f"感知阶段异常: {type(exc).__name__}: {exc}"
            r.timings_ms["perception"] = (time.perf_counter() - t1) * 1000.0

            if geometry_source is not None and r.perception is not None:
                started = time.perf_counter()
                try:
                    enriched = deepcopy(r.perception)
                    r.geometry = attach_geometry(enriched, image, array, geometry_source)
                    r.perception = enriched
                except Exception:  # noqa: BLE001
                    logger.exception("几何证据异常，保留原始检测结果")
                    r.geometry = {"status": "invalid_evidence"}
                r.timings_ms["geometry"] = (time.perf_counter() - started) * 1000.0

        # --- ③ 建议 ---
        t2 = time.perf_counter()
        for r in results:
            if "input" in r.skipped:
                r.advisory = self.generator.from_unavailable(r.skipped["input"])
            elif r.blocked:
                r.advisory = self.generator.generate(visibility=r.visibility)
            elif "gate" in r.skipped and self.scorer is not None:
                r.advisory = self.generator.from_unavailable(r.skipped["gate"])
            elif r.perception is None and "perception" in r.skipped:
                r.advisory = self.generator.from_unavailable(r.skipped["perception"])
            else:
                r.advisory = self.generator.generate(
                    visibility=r.visibility, perception=r.perception
                )
        advisory_ms = (time.perf_counter() - t2) * 1000.0
        for r in results:
            r.timings_ms["advisory"] = advisory_ms / max(len(results), 1)
            r.timings_ms["total"] = sum(r.timings_ms.values())

        return results
