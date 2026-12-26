"""Render current observations onto a copy of the source image."""

from collections.abc import Sequence
from math import ceil, floor

import cv2

from .domain import Detection, Image, TrackedObject


def annotate(
    image: Image,
    detections: Sequence[Detection],
    tracks: Sequence[TrackedObject] | None,
) -> Image:
    output = image.copy()
    observations = (
        ((d, "") for d in detections)
        if tracks is None
        else ((t.detection, f" #{t.track_id}") for t in tracks)
    )
    for detection, identity in observations:
        box = detection.box
        start = floor(box.x1), floor(box.y1)
        cv2.rectangle(
            output, start, (ceil(box.x2) - 1, ceil(box.y2) - 1), (40, 220, 100), 2
        )
        cv2.putText(
            output,
            f"{detection.label}{identity} {detection.confidence:.2f}",
            (start[0], max(12, start[1] - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 220, 100),
            1,
            cv2.LINE_AA,
        )
    return output
