"""Ultralytics integration boundary."""

from .config import Config
from .domain import BoundingBox, Detection, Image, TrafficClass


class YoloDetector:
    def __init__(self, config: Config):
        from ultralytics import YOLO

        self._model = YOLO(config.model)
        if self._model.task != "detect":
            raise ValueError("a YOLO detection checkpoint is required")
        self._classes = {
            idx: TrafficClass(name)
            for idx, name in self._model.names.items()
            if name in config.classes
        }
        if set(self._classes.values()) != set(config.classes):
            raise ValueError("model lacks requested classes")
        self._settings = {
            "conf": config.confidence,
            "imgsz": config.image_size,
            "device": config.device,
            "max_det": config.max_detections,
            "classes": list(self._classes),
            "verbose": False,
        }

    def detect(self, image: Image) -> list[Detection]:
        """Copy completed predictions back to CPU before returning."""
        result = self._model.predict(source=image, **self._settings)[0]
        boxes = result.boxes
        if boxes is None:
            return []
        boxes = boxes.cpu().numpy()
        return [
            Detection(
                BoundingBox(*map(float, coords)),
                self._classes[int(label)],
                float(score),
            )
            for coords, label, score in zip(
                boxes.xyxy, boxes.cls, boxes.conf, strict=True
            )
            if coords[2] > coords[0] and coords[3] > coords[1]
        ]
