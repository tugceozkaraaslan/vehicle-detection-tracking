"""A synchronous single-session orchestrator with explicit stage results."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

from .domain import Detection, FrameData, Image, TrackedObject
from .performance import Performance, PerformanceMonitor


class VideoSource(Protocol):
    @property
    def fps(self) -> float: ...
    def __iter__(self) -> Iterator[FrameData]: ...


class ObjectDetector(Protocol):
    def detect(self, image: Image) -> Sequence[Detection]: ...


class ObjectTracker(Protocol):
    def reset(self) -> None: ...
    def update(
        self, detections: Sequence[Detection], timestamp: float
    ) -> Sequence[TrackedObject]: ...


class FrameSink(Protocol):
    def write(self, image: Image) -> None: ...


Renderer = Callable[[Image, Sequence[Detection], Sequence[TrackedObject] | None], Image]


@dataclass
class Pipeline:
    detector: ObjectDetector
    tracker: ObjectTracker | None
    render: Renderer

    def run(self, source: VideoSource, sink: FrameSink) -> Performance:
        """Reset session state, stream frames, and measure read-through-write time."""
        if self.tracker is not None:
            self.tracker.reset()
        monitor = PerformanceMonitor()
        for frame in source:
            with monitor.detection():
                detections = self.detector.detect(frame.image)
            tracks = None
            if self.tracker is not None:
                with monitor.tracking():
                    tracks = self.tracker.update(detections, frame.timestamp)
            sink.write(self.render(frame.image, detections, tracks))
            monitor.frame_written()
        return monitor.finish(source.fps)
