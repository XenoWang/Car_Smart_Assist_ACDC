"""Prepare a local research-only A/B night sampling plan. No training or data export."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from car_smart_assist.data.night_mix import build_night_mix  # noqa: E402
from prepare_bdd_night import write_index  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="生成独立夜间训练对照的采样计划，不启动训练")
    parser.add_argument("--receipt", required=True, type=Path, help="已验收的本地清单回执")
    parser.add_argument("--receipt-sha256", required=True, help="事先核对的回执摘要")
    parser.add_argument("--output", required=True, type=Path, help="报告目录中的全新 JSON 文件")
    args = parser.parse_args(argv)
    reports = ROOT / "artifacts/reports"
    dest = args.output.resolve()
    if (reports.resolve() != reports or not dest.is_relative_to(reports)
            or dest.suffix.lower() != ".json" or dest.exists() or args.output.is_symlink()):
        parser.error("输出必须是项目报告目录中的全新 JSON 文件")
    plan = build_night_mix(
        ROOT / "data/processed/acdc_lost_and_found_yolo/manifest.json",
        ROOT / "data/external/bdd100k", args.receipt.resolve(strict=True), args.receipt_sha256,
    )
    write_index(dest, plan)
    print(json.dumps({"samples_per_arm": plan["samples_per_arm"], "balance": plan["balance"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
