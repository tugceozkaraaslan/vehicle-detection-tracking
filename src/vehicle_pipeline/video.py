"""Local-file OpenCV adapters and transactional MP4 publication."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from .domain import FrameData, Image


@dataclass
class OpenCVVideoSource:
    """Single-pass source owned by open_video's context manager."""

    capture: cv2.VideoCapture
    fps: float
    size: tuple[int, int]
    frame_count: int

    def __iter__(self) -> Iterator[FrameData]:
        index = 0
        previous = 0.0
        anchor_index = 0
        anchor_time = 0.0
        origin = None
        while True:
            ok, image = self.capture.read()
            if not ok:
                if index and index == self.frame_count:
                    return
                # A known remaining frame and a successful seek are required to retry.
                if (
                    0 < index < self.frame_count
                    and self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    and self.capture.get(cv2.CAP_PROP_POS_FRAMES) == index
                ):
                    ok, image = self.capture.read()
                if not ok:
                    raise OSError(
                        f"cannot confirm end of stream or read source frame {index}"
                    )
            raw = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if index == 0 and isfinite(raw) and raw >= 0:
                origin = raw
            timestamp = anchor_time + (index - anchor_index) / self.fps
            if origin is not None and isfinite(raw) and raw - origin > previous:
                timestamp = raw - origin
                anchor_index, anchor_time = index, timestamp
            frame = FrameData(image, index, timestamp)
            if frame.image.shape[1::-1] != self.size:
                raise ValueError(f"frame {index} dimensions differ from metadata")
            yield frame
            previous = timestamp
            index += 1


@contextmanager
def open_video(path: Path) -> Iterator[OpenCVVideoSource]:
    if not path.is_file():
        raise FileNotFoundError(path)
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise OSError(f"unreadable video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        dimensions = [
            capture.get(prop)
            for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)
        ]
        if (
            not isfinite(fps)
            or fps <= 0
            or any(not isfinite(x) or x < 1 or not x.is_integer() for x in dimensions)
        ):
            raise ValueError("invalid source FPS or dimensions")
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        yield OpenCVVideoSource(
            capture,
            fps,
            (int(dimensions[0]), int(dimensions[1])),
            int(count) if isfinite(count) and count > 0 else 0,
        )
    finally:
        capture.release()


class VideoWriter:
    def __init__(self, writer: cv2.VideoWriter, size: tuple[int, int]):
        self._writer = writer
        self._size = size
        self.frames = 0

    def write(self, image: Image) -> None:
        if (
            image.shape != (self._size[1], self._size[0], 3)
            or image.dtype.name != "uint8"
        ):
            raise ValueError("output frame format changed")
        self._writer.write(image)
        self.frames += 1


def validate_output(path: Path) -> None:
    if path.suffix.lower() != ".mp4" or not path.parent.is_dir():
        raise ValueError("output requires an existing directory and .mp4 suffix")
    if path.exists():
        raise FileExistsError(path)


@contextmanager
def open_writer(path: Path, fps: float, size: tuple[int, int]) -> Iterator[VideoWriter]:
    validate_output(path)
    if any(x <= 0 or x % 2 for x in size) or not isfinite(fps) or fps <= 0:
        raise ValueError("MP4 requires positive even dimensions and positive FPS")
    with NamedTemporaryFile(dir=path.parent, suffix=".mp4", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        encoder = cv2.VideoWriter(
            str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
        )
        try:
            if not encoder.isOpened():
                raise OSError("MP4 encoder unavailable")
            sink = VideoWriter(encoder, size)
            yield sink
        finally:
            encoder.release()
        with open_video(temporary) as check:
            if (
                check.size != size
                or not isclose(check.fps, fps, rel_tol=1e-3)
                or sum(1 for _ in check) != sink.frames
            ):
                raise OSError("encoded video failed verification")
        # Windows rename is atomic and fails if the destination exists.
        if os.name == "nt":
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
