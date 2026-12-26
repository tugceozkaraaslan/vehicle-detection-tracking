from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from vehicle_pipeline import cli, video
from vehicle_pipeline.domain import BoundingBox, Detection, TrafficClass
from vehicle_pipeline.pipeline import Pipeline
from vehicle_pipeline.render import annotate
from vehicle_pipeline.tracking import CentroidTracker
from vehicle_pipeline.video import open_video, open_writer


class Detector:
    def __init__(self):
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        return (
            []
            if self.calls == 2
            else [Detection(BoundingBox(8, 8, 40, 32), TrafficClass.BUS, 0.7)]
        )


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
    assert writer.isOpened()
    try:
        for _ in range(4):
            writer.write(np.zeros((64, 96, 3), np.uint8))
    finally:
        writer.release()
    return path


@pytest.mark.parametrize("tracking", [False, True])
def test_stream(clip, tmp_path, tracking):
    output = tmp_path / "result.mp4"
    detector = Detector()
    observations = []

    def render(image, detections, tracks):
        observations.append(None if tracks is None else [t.track_id for t in tracks])
        result = annotate(image, detections, tracks)
        assert not image.any()
        return result

    pipeline = Pipeline(detector, CentroidTracker(10, 1) if tracking else None, render)
    with (
        open_video(clip) as source,
        open_writer(output, source.fps, source.size) as sink,
    ):
        stats = pipeline.run(source, sink)
        assert not output.exists()
    assert not source.capture.isOpened()
    assert detector.calls == stats.frames == 4
    assert stats.processing_fps > 0 and stats.source_fps == 10
    assert (stats.tracking is not None) == tracking
    assert observations == ([[1], [], [1], [1]] if tracking else [None] * 4)
    with open_video(output) as result:
        frames = list(result)
    assert [f.timestamp for f in frames] == pytest.approx([0, 0.1, 0.2, 0.3])
    assert [f.index for f in frames] == list(range(4))
    assert frames[0].image.max() > 100


def test_cli_detection_only(clip, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "YoloDetector", lambda config: Detector())
    monkeypatch.setattr(
        cli, "CentroidTracker", lambda *args: pytest.fail("unexpected tracker")
    )
    output = tmp_path / "out.mp4"
    assert cli.main([str(clip), str(output), "--detection-only"]) == 0
    before = output.read_bytes()
    assert cli.main([str(clip), str(output)]) == 1
    assert output.read_bytes() == before


@pytest.mark.parametrize("exception", [KeyboardInterrupt, RuntimeError])
def test_aborted_output(clip, tmp_path, exception):
    output = tmp_path / "aborted.mp4"
    with (
        pytest.raises(exception),
        open_video(clip) as source,
        open_writer(output, source.fps, source.size) as sink,
    ):
        sink.write(next(iter(source)).image)
        raise exception
    assert not source.capture.isOpened()
    assert not list(tmp_path.glob("*.mp4"))


def test_failed_writer_open(tmp_path, monkeypatch):
    encoder = Mock()
    encoder.isOpened.return_value = False
    monkeypatch.setattr(cv2, "VideoWriter", lambda *args: encoder)
    with pytest.raises(OSError), open_writer(tmp_path / "result.mp4", 10, (32, 32)):
        pytest.fail("unexpected open")
    encoder.release.assert_called_once()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "prop,value", [(cv2.CAP_PROP_FPS, 0), (cv2.CAP_PROP_FRAME_WIDTH, float("nan"))]
)
def test_invalid_metadata(clip, monkeypatch, prop, value):
    capture = Mock()
    capture.get.side_effect = lambda which: value if which == prop else 10.0
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: capture)
    with pytest.raises(ValueError), open_video(clip):
        pytest.fail("invalid metadata accepted")
    capture.release.assert_called_once()


@pytest.mark.parametrize("recover", [False, True])
def test_retry(recover):
    capture = Mock()
    image = np.zeros((8, 8, 3), np.uint8)
    capture.read.side_effect = [
        (True, image),
        (False, None),
        (recover, image),
        (False, None),
    ]
    capture.get.side_effect = lambda prop: (
        1.0 if prop == cv2.CAP_PROP_POS_FRAMES else 0.0
    )
    source = video.OpenCVVideoSource(capture, 10, (8, 8), 2)
    if recover:
        assert [f.timestamp for f in source] == pytest.approx([0, 0.1])
    else:
        with pytest.raises(OSError):
            list(source)
    capture.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 1)


def test_missing_and_unreadable(tmp_path):
    path = Path(tmp_path / "bad.mp4")
    with pytest.raises(FileNotFoundError), open_video(path):
        pass
    path.write_bytes(b"invalid video")
    with pytest.raises(OSError), open_video(path):
        pass


def test_destination_appears_during_encode(tmp_path):
    output = tmp_path / "contended.mp4"
    with pytest.raises(FileExistsError), open_writer(output, 10, (32, 32)) as sink:
        sink.write(np.zeros((32, 32, 3), np.uint8))
        output.write_bytes(b"competing session")
    assert output.read_bytes() == b"competing session"
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("image", [None, np.zeros((4, 4, 3), np.uint8)])
def test_bad_decoded_image(image):
    capture = Mock()
    capture.read.return_value = True, image
    capture.get.return_value = 0.0
    source = video.OpenCVVideoSource(capture, 10, (8, 8), 1)
    with pytest.raises(ValueError):
        next(iter(source))


def test_ambiguous_eof():
    capture = Mock()
    capture.read.side_effect = [(True, np.zeros((8, 8, 3), np.uint8)), (False, None)]
    capture.get.return_value = 0.0
    with pytest.raises(OSError, match="cannot confirm end"):
        list(video.OpenCVVideoSource(capture, 10, (8, 8), 0))
    capture.set.assert_not_called()
