"""Thin CLI conductor for the 5-layer OrbitLab Edge Sentinel pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import logging
import sys
import time

from src.pipeline import EdgeSentinelPipeline
from src.schemas import load_config

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    """Configure UTC-timestamped logging to stderr."""
    root = logging.getLogger()
    if root.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    formatter = logging.Formatter(
        "%(asctime)sZ %(levelname)s %(name)s: %(message)s", "%Y-%m-%dT%H:%M:%S"
    )
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    root.setLevel(logging.INFO)
    root.addHandler(handler)


def main(argv: Sequence[str] | None = None) -> int:
    """Load config, run the 5-layer pipeline, log summary, and return exit code."""
    _configure_logging()
    parser = argparse.ArgumentParser(description="OrbitLab Edge Sentinel runner")
    parser.add_argument(
        "--config", default="config/pipeline.yaml", help="Path to YAML pipeline config"
    )
    args = parser.parse_args(argv)
    summary = EdgeSentinelPipeline(load_config(args.config)).run()
    logger.info("Pipeline summary: %s", json.dumps(summary, sort_keys=True))
    return 1 if summary.get("aborted_weight_corruption") else 0


if __name__ == "__main__":
    raise SystemExit(main())
