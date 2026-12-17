"""Prepare the second local night sampling plan. No training or inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from car_smart_assist.data.night_mix_v2 import build_night_mix_v2  # noqa: E402
from prepare_bdd_night import write_index  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="生成第二版夜间整图配额，保留第一版，不启动训练")
    parser.add_argument("--baseline", type=Path, required=True, help="第一版验收回执")
    parser.add_argument("--baseline-sha256", required=True, help="事先核对的第一版回执摘要")
    parser.add_argument("--intake", type=Path, required=True, help="第一版绑定的外部数据准入回执")
    parser.add_argument("--output", type=Path, required=True, help="新报告目录中的独立 JSON 文件")
    args = parser.parse_args(argv)
    reports = ROOT / "artifacts/reports"
    dest = args.output.resolve()
    baseline = args.baseline.resolve(strict=True)
    intake = args.intake.resolve(strict=True)
    if (reports.resolve() != reports or not dest.is_relative_to(reports)
            or dest.is_relative_to(baseline.parent) or dest.is_relative_to(intake.parent)
            or dest.suffix.lower() != ".json" or dest.exists() or args.output.is_symlink()):
        parser.error("输出必须是报告目录中的新文件，不可写入原清单及准入目录")
    plan = build_night_mix_v2(ROOT / "data/processed/acdc_lost_and_found_yolo/manifest.json",
                              ROOT / "data/external/bdd100k", intake, baseline, args.baseline_sha256)
    write_index(dest, plan)
    print(json.dumps({k: plan[k] for k in ("samples_per_arm", "fine_fields", "replay_counts",
                                             "v1_counts", "v2_counts", "balance")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
