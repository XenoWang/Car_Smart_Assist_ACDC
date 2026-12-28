"端到端管线演示：图像 -> 能见度门控 -> 司机提示。"

from __future__ import annotations

import argparse
import json
import logging
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="端到端管线演示")
    p.add_argument("--config", default=None)
    p.add_argument("--recovery-dir", type=Path, help="显式选择可信的独立三模型恢复目录")
    p.add_argument("--checkpoint", default=None, help="门控权重，默认取配置里的路径")
    p.add_argument("--image", action="append", default=None, help="指定图像，可重复")
    p.add_argument("--image-range", nargs=2, type=float, metavar=("MIN", "MAX"),
                   help="指定图片的固定码值范围，例如已处理12位图像为0 4095")
    p.add_argument("--synthetic", action="store_true", help="额外跑合成退化对照")
    p.add_argument("--device", default=None)
    p.add_argument("--weather-config", default=None, help="新天气模型配置；省略时沿用当前默认天气模型")
    p.add_argument("--weather-loss", choices=("focal", "asl"), default=None, help="用于金字塔天气候选；注意力候选固定使用 ASL")
    p.add_argument("--weather-checkpoint", default=None, help="指定天气权重，默认从所选配置读取")
    p.add_argument("--json", action="store_true")
    p.add_argument("--log-level", default="WARNING")
    args = p.parse_args()
    if args.recovery_dir is not None and any(
        v is not None for v in (args.config, args.checkpoint, args.weather_config, args.weather_checkpoint, args.weather_loss)
    ):
        p.error("--recovery-dir 不能与其他模型配置或权重覆盖混用")
    if args.weather_loss is None:
        args.weather_loss = "focal"
    if args.config is None:
        args.config = "configs/model/visibility.yaml"
    if args.image_range is not None:
        low, high = args.image_range
        if not all(map(isfinite, (low, high, high - low))) or high <= low:
            p.error("--image-range 必须是有限且递增的码值范围")
        if not args.image:
            p.error("--image-range 需要显式 --image")
    return args


def build_samples(root: Path, cfg: dict, *, readers=None) -> list[tuple[str, np.ndarray | Path]]:
    """每个天气子集抽一张 + 一张正常天气参考图。"""
    if readers is None:
        from car_smart_assist.perception.visibility.dataset import list_adverse_images, list_ref_images
    else:
        list_ref_images, list_adverse_images = readers

    dcfg = cfg.get("data", {})
    acdc = root / dcfg.get("acdc_root", "data/raw/acdc")
    manifest = dcfg.get("cleaning_manifest")
    samples: list[tuple[str, np.ndarray | Path]] = []

    refs = list_ref_images(acdc, cleaning_manifest=manifest, project_root=root)
    if refs:
        samples.append(("正常天气参考图", refs[0]))

    for cond in ("fog", "night", "rain", "snow"):
        paths = list_adverse_images(
            acdc, [cond], cleaning_manifest=manifest, project_root=root
        )
        if paths:
            samples.append((f"真实 {cond}", paths[0]))
    return samples


def main() -> int:
    args = parse_args()
    from car_smart_assist.inference.pipeline import InferencePipeline

    # Editable checkouts own their configuration. Installed packages use the caller's project.
    source = Path(__file__).resolve().parents[2]
    root = source.parent if source.name == "src" and (source.parent / "pyproject.toml").is_file() else Path.cwd()
    return run(args, root, InferencePipeline.from_config, build_samples)


def run(args: argparse.Namespace, root: Path, from_config, sample_builder) -> int:
    import numpy as np
    import yaml

    from car_smart_assist.data.image_input import ImageFrame
    from car_smart_assist.inference.pipeline import _to_array

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.WARNING),
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        if getattr(args, "recovery_dir", None) is not None:
            from car_smart_assist.inference.recovery import load_recovery_pipeline

            pipe = load_recovery_pipeline(args.recovery_dir, project_root=root, device=args.device)
            cfg = pipe.cfg["visibility"]
        else:
            cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))["visibility"]

            pipe = from_config(
                cfg, project_root=root, checkpoint=args.checkpoint, device=args.device,
                weather_config=args.weather_config, weather_loss=args.weather_loss,
                weather_checkpoint=args.weather_checkpoint,
            )

        if args.image:
            value_range = getattr(args, "image_range", None)
            samples = [
                (Path(p).name, ImageFrame(Path(p), value_range=tuple(value_range)) if value_range else Path(p))
                for p in args.image
            ]
        else:
            samples = sample_builder(root, cfg)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        logging.error("无法启动推理：%s", exc)
        return 2

    if args.synthetic:
        from car_smart_assist.perception.visibility import degrade

        base = None
        for name, image in samples:
            try:
                base = _to_array(image)
            except Exception as exc:  # noqa: BLE001
                logging.warning("合成对照底图不可用（%s）: %s: %s", name, type(exc).__name__, exc)
                continue
            break
        if base is None:
            logging.warning("没有可解码的样本，已跳过合成退化对照")
        else:
            for kind in ("fog", "darkness", "occlusion", "blur"):
                samples.append((f"合成 {kind} @1.0", degrade(base, kind, 1.0, seed=0)[0]))

    # 全黑帧：不属于任何数据集，但它是「看不见」最直接的形式，值得做对照
    samples.append(("全黑帧（对照）", np.zeros((1080, 1920, 3), dtype=np.uint8)))

    results = pipe.run_batch([img for _, img in samples])

    if args.json:
        print(json.dumps(
            [{"name": n, **r.to_dict()} for (n, _), r in zip(samples, results, strict=True)],
            ensure_ascii=False, indent=2,
        ))
        return 0

    print("=" * 92)
    print(f"{'样本':<22}{'能见度':<10}{'信息量':>8}{'接管':>6}{'风险':>10}  提示")
    print("-" * 92)
    for (name, _), r in zip(samples, results, strict=True):
        v = r.visibility
        a = r.advisory
        info = f"{v.information:.3f}" if v else "n/a"
        lvl = v.level.value if v else "n/a"
        print(
            f"{name:<22}{lvl:<10}{info:>8}"
            f"{('是' if a.should_takeover else '否'):>6}{a.risk_level.value:>10}  {a.text}"
        )
        if "input" in r.skipped:
            print(f"  {r.skipped['input']}")
        if r.weather_warning:
            print(f"  天气提醒：{r.weather_warning}")

    print("-" * 92)
    t = results[-1].timings_ms
    gate_ms = t.get("gate")
    if gate_ms is not None:
        print(f"末帧门控内部诊断: {gate_ms:.1f}ms（批内均摊，非端到端性能量测）")
    skipped_frames = [(name, result.skipped)
                      for (name, _), result in zip(samples, results, strict=True) if result.skipped]
    if skipped_frames:
        print("\n本次运行中被跳过的阶段（如实反映实现进度，不是异常）:")
        for name, skipped in skipped_frames:
            for stage, reason in skipped.items():
                print(f"  - {name} / {stage}: {reason}")
    print("\n提示文案措辞自检（不应有越权承诺）:")
    from car_smart_assist.advisory.prompt.templates import check_wording

    bad = 0
    for r in results:
        texts = [r.advisory.text]
        if r.weather_warning:
            texts.append(r.weather_warning)
        for text in texts:
            probs = check_wording(text)
            if probs:
                bad += 1
                print(f"  ✗ {text}: {probs}")
    print("  全部通过" if not bad else f"  {bad} 条不合格")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
