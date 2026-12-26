"""Headless command-line composition root."""

import argparse
import logging
from pathlib import Path

import cv2
import yaml

from .config import Config
from .detection import YoloDetector
from .pipeline import Pipeline
from .render import annotate
from .tracking import CentroidTracker
from .video import open_video, open_writer, validate_output

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Annotate a local traffic video")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--detection-only", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        config = Config.load(args.config) if args.config else Config()
        validate_output(args.output)
        with (
            open_video(args.input) as source,
            open_writer(args.output, source.fps, source.size) as sink,
        ):
            tracker = (
                CentroidTracker(config.max_distance, config.max_missed)
                if config.tracking and not args.detection_only
                else None
            )
            pipeline = Pipeline(YoloDetector(config), tracker, annotate)
            stats = pipeline.run(source, sink)
        log.info("Published %s | %s", args.output, stats)
        return 0
    except KeyboardInterrupt:
        log.warning("Interrupted")
        return 130
    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        cv2.error,
        yaml.YAMLError,
    ) as exc:
        log.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
