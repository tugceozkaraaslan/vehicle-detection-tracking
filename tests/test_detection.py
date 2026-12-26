import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from vehicle_pipeline.config import Config
from vehicle_pipeline.detection import YoloDetector
from vehicle_pipeline.domain import BoundingBox, Detection, TrafficClass


@pytest.mark.parametrize("empty", [True, False])
def test_adapter(monkeypatch, empty):
    import sys

    model = Mock()
    model.task = "detect"
    model.names = {0: "person", 2: "car", 5: "bus"}
    boxes = Mock()
    boxes.cpu.return_value.numpy.return_value = SimpleNamespace(
        xyxy=[] if empty else [[3, 5, 17, 27]],
        cls=[] if empty else [2],
        conf=[] if empty else [0.8],
    )
    model.predict.return_value = [SimpleNamespace(boxes=boxes)]
    monkeypatch.setitem(
        sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda path: model)
    )
    detector = YoloDetector(Config(classes=(TrafficClass.CAR,)))
    image = np.zeros((32, 48, 3), np.uint8)
    assert detector.detect(image) == (
        [] if empty else [Detection(BoundingBox(3, 5, 17, 27), TrafficClass.CAR, 0.8)]
    )
    model.predict.assert_called_once_with(
        source=image,
        conf=0.25,
        imgsz=640,
        device="cpu",
        max_det=300,
        classes=[2],
        verbose=False,
    )


@pytest.mark.real_model
def test_local_checkpoint(tmp_path):
    path = os.environ.get("VEHICLE_YOLO_CHECKPOINT")
    if not path:
        pytest.skip("set VEHICLE_YOLO_CHECKPOINT to an existing local yolo26n.pt")
    assert Path(path).is_file()
    detector = YoloDetector(Config(model=path, image_size=320))
    import cv2
    import ultralytics

    fixture = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    image = cv2.imread(str(fixture))
    assert image is not None
    result = detector.detect(image)
    assert any(d.label == TrafficClass.BUS for d in result)
    assert all(
        d.box.x2 <= image.shape[1] and d.box.y2 <= image.shape[0] for d in result
    )

    # Drive the same checkpoint through CLI configuration, tracking and MP4 I/O.
    import yaml

    from vehicle_pipeline.cli import main
    from vehicle_pipeline.video import open_video, open_writer

    source, output = tmp_path / "scene.mp4", tmp_path / "annotated.mp4"
    with open_writer(source, 5, image.shape[1::-1]) as sink:
        for _ in range(3):
            sink.write(image)
    settings = tmp_path / "scene.yaml"
    settings.write_text(yaml.safe_dump({"model": path, "image_size": 320}))
    assert main([str(source), str(output), "--config", str(settings)]) == 0
    with open_video(output) as annotated:
        assert annotated.fps == pytest.approx(5)
        assert sum(1 for _ in annotated) == 3
