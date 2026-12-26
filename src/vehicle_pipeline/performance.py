"""Session-local wall-clock measurements in seconds and milliseconds."""

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class Latency:
    mean_ms: float
    p95_ms: float

    @classmethod
    def summarize(cls, seconds: list[float]) -> "Latency":
        ms = np.asarray(seconds) * 1000
        return cls(float(ms.mean()), float(np.percentile(ms, 95)))


@dataclass(frozen=True)
class Performance:
    frames: int
    source_fps: float
    duration_s: float
    processing_fps: float
    detection: Latency
    tracking: Latency | None
    end_to_end: Latency


class PerformanceMonitor:
    """Collect exact per-frame samples for a single run."""

    def __init__(self) -> None:
        self._start = self._frame_start = perf_counter()
        self._detection: list[float] = []
        self._tracking: list[float] = []
        self._frames: list[float] = []

    @contextmanager
    def _measure(self, samples: list[float]) -> Iterator[None]:
        start = perf_counter()
        yield
        samples.append(perf_counter() - start)

    def detection(self) -> AbstractContextManager[None]:
        return self._measure(self._detection)

    def tracking(self) -> AbstractContextManager[None]:
        return self._measure(self._tracking)

    def frame_written(self) -> None:
        end = perf_counter()
        self._frames.append(end - self._frame_start)
        self._frame_start = end

    def finish(self, source_fps: float) -> Performance:
        elapsed = perf_counter() - self._start
        if not self._frames:
            raise ValueError("source produced zero frames")
        return Performance(
            len(self._frames),
            source_fps,
            elapsed,
            len(self._frames) / elapsed,
            Latency.summarize(self._detection),
            Latency.summarize(self._tracking) if self._tracking else None,
            Latency.summarize(self._frames),
        )
