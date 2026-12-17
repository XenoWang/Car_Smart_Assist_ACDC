"""Create a local BDD100K night research index. Never download, train or publish."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from car_smart_assist.data.bdd_night import night_manifest  # noqa: E402


def write_index(output: Path, manifest: dict) -> None:
    """Publish one verified file atomically, without replacing an earlier index."""
    payload = (json.dumps(manifest, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode("utf8")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".night-index-") as temp:
        staged = Path(temp) / "index.json"
        with staged.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if staged.read_bytes() != payload:
            raise OSError("Night index staging mismatch")
        os.link(staged, output)
        if output.read_bytes() != payload:
            raise OSError("Night index publication mismatch")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="仅为已获许可的本地 BDD100K 检测数据创建夜间研究清单")
    parser.add_argument("--root", type=Path, required=True, help="包含 images/100k 和 labels/det_20 的根目录")
    parser.add_argument("--attributes-dir", type=Path, help="可选，含同源逐图时间属性的 JSON 目录")
    parser.add_argument("--output", type=Path, required=True, help="未使用的清单路径，必须在来源目录之外")
    args = parser.parse_args(argv)
    root, output = args.root.resolve(), args.output.resolve()
    forbidden = [root, (ROOT / "data").resolve()]
    if args.attributes_dir:
        forbidden.append(args.attributes_dir.resolve())
    if any(output.is_relative_to(p) for p in forbidden) or output.exists() or args.output.is_symlink():
        parser.error("请在数据目录之外指定新的清单文件，不得覆盖历史结果")
    source = ROOT / "data/processed/acdc_lost_and_found_yolo/manifest.json"
    report = night_manifest(root, source, args.attributes_dir)
    write_index(output, report)
    print(json.dumps({role: pool["counts"] for role, pool in report["pools"].items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
