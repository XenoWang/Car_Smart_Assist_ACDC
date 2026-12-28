"""Repository entry point for the packaged pipeline CLI."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml as yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from car_smart_assist.cli import main as pipeline_cli  # noqa: E402
from car_smart_assist.inference.pipeline import InferencePipeline  # noqa: E402
from car_smart_assist.perception.visibility.dataset import (  # noqa: E402
    list_adverse_images,
    list_ref_images,
)

parse_args = pipeline_cli.parse_args


def build_samples(root: Path, cfg: dict):
    return pipeline_cli.build_samples(root, cfg, readers=(list_ref_images, list_adverse_images))


def main() -> int:
    return pipeline_cli.run(
        parse_args(), Path(__file__).resolve().parents[1], InferencePipeline.from_config, build_samples
    )


if __name__ == "__main__":
    raise SystemExit(main())
