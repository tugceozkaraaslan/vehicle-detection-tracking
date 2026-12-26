import numpy as np
import pytest

from vehicle_pipeline.config import Config
from vehicle_pipeline.domain import (
    BoundingBox,
    Detection,
    FrameData,
    TrackedObject,
    TrafficClass,
)
from vehicle_pipeline.tracking import CentroidTracker


def det(x=0, label=TrafficClass.CAR):
    return Detection(BoundingBox(x, 1, x + 4, 5), label, 0.8)


def test_geometry():
    box = det().box
    assert box.center == (2, 3)
    assert box.area == 16
    assert box.iou(det(2).box) == pytest.approx(1 / 3)
    assert box.iou(det(4).box) == 0
    assert box.iou(box) == 1


@pytest.mark.parametrize(
    "factory",
    [
        lambda: BoundingBox(0, 0, 0, 1),
        lambda: BoundingBox(-1, 0, 1, 1),
        lambda: BoundingBox(0, 0, float("nan"), 1),
        lambda: Detection(det().box, "car", 0),
        lambda: Detection(det().box, TrafficClass.CAR, 1.1),
        lambda: TrackedObject(True, det(), 0, 1),
        lambda: FrameData(np.zeros((0, 1, 3), np.uint8), 0, 0),
        lambda: FrameData(np.zeros((2, 2, 3)), 0, 0),
        lambda: FrameData(np.zeros((2, 2, 3), np.uint8), -1, 0),
    ],
)
def test_invalid_domain(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "content",
    [
        "[]",
        "unknown: yes",
        "tracking: 1",
        "device: invalid",
        "max_missed: -1",
        "max_distance: .nan",
        "classes: car",
        "classes: [car, car]",
        "classes: [boat]",
        "confidence: 2",
        "image_size: true",
        "tracking: false\nmax_missed: 2",
    ],
)
def test_invalid_config(tmp_path, content):
    path = tmp_path / "settings.yaml"
    path.write_text(content)
    with pytest.raises(ValueError):
        Config.load(path)


def test_config(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("tracking: false\nclasses: [car]")
    assert Config.load(path) == Config(classes=(TrafficClass.CAR,), tracking=False)


def test_association():
    tracker = CentroidTracker(5, 1)
    first = tracker.update([det(0), det(10), det(5, TrafficClass.BUS)], 0)
    assert [t.track_id for t in first] == [1, 2, 3]
    tied = tracker.update([det(5), det(5), det(5, TrafficClass.BUS)], 1)
    assert [t.track_id for t in tied] == [1, 2, 3]
    assert tracker.update([], 2) == []
    seen = tracker.update([det(5, TrafficClass.BUS), det(25)], 3)
    assert [(t.track_id, t.observations) for t in seen] == [(3, 3), (4, 1)]
    assert tracker.update([det(5)], 4)[0].track_id == 5
    with pytest.raises(ValueError):
        tracker.update([], 3)
    tracker.reset()
    assert tracker.update([det()], 0)[0].track_id == 1


def test_class_and_zero_tolerance():
    tracker = CentroidTracker(0, 0)
    assert tracker.update([det()], 0)[0].track_id == 1
    assert tracker.update([det(label=TrafficClass.BUS)], 1)[0].track_id == 2
    assert tracker.update([det()], 2)[0].track_id == 3
