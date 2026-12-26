"""Deterministic class-aware greedy centroid association."""

from collections.abc import Sequence
from math import dist

from .domain import Detection, TrackedObject, integer, number


class CentroidTracker:
    def __init__(self, max_distance: float, max_missed: int):
        number(max_distance, "max_distance")
        integer(max_missed, "max_missed", 0)
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.reset()

    def reset(self) -> None:
        self._active: dict[int, tuple[TrackedObject, int]] = {}
        self._next_id = 1
        self._timestamp = 0.0

    def update(
        self, detections: Sequence[Detection], timestamp: float
    ) -> list[TrackedObject]:
        """Return observations in input order. Resolve distance ties by ID then input order."""
        number(timestamp, "timestamp", self._timestamp)
        candidates = []
        for identity, (track, _) in self._active.items():
            for index, detection in enumerate(detections):
                if detection.label == track.detection.label:
                    distance = dist(track.detection.box.center, detection.box.center)
                    if distance <= self.max_distance:
                        candidates.append((distance, identity, index))
        assigned: dict[int, int] = {}
        used: set[int] = set()
        for _, identity, index in sorted(candidates):
            if identity not in used and index not in assigned:
                assigned[index] = identity
                used.add(identity)
        active = {
            identity: (track, missed + 1)
            for identity, (track, missed) in self._active.items()
            if identity not in used and missed < self.max_missed
        }
        observed = []
        for index, detection in enumerate(detections):
            identity = assigned.get(index)
            observations = 1
            if identity is None:
                identity = self._next_id
                self._next_id += 1
            else:
                observations += self._active[identity][0].observations
            track = TrackedObject(identity, detection, timestamp, observations)
            active[identity] = track, 0
            observed.append(track)
        self._active = active
        self._timestamp = timestamp
        return observed
