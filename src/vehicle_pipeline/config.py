"""Strict YAML settings with defaults shared by the CLI and API."""

from dataclasses import dataclass
from pathlib import Path
from re import fullmatch
from typing import Self

import yaml

from .domain import TrafficClass, integer, number


@dataclass(frozen=True, slots=True)
class Config:
    model: str = "yolo26n.pt"
    confidence: float = 0.25
    image_size: int = 640
    device: str = "cpu"
    classes: tuple[TrafficClass, ...] = tuple(TrafficClass)
    max_detections: int = 300
    tracking: bool = True
    max_distance: float = 60
    max_missed: int = 5

    def __post_init__(self) -> None:
        for value in (self.model, self.device):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("model and device must be nonempty strings")
        if not fullmatch(r"cpu|mps|cuda(?::[0-9]+)?|[0-9]+", self.device):
            raise ValueError("expected cpu, mps or a single CUDA device")
        integer(self.image_size, "image_size", 1)
        integer(self.max_detections, "max_detections", 1)
        integer(self.max_missed, "max_missed", 0)
        number(self.max_distance, "max_distance")
        number(self.confidence, "confidence")
        if self.confidence > 1 or type(self.tracking) is not bool:
            raise ValueError("invalid confidence or tracking flag")
        if (
            not isinstance(self.classes, tuple)
            or not self.classes
            or any(not isinstance(c, TrafficClass) for c in self.classes)
            or len(set(self.classes)) != len(self.classes)
        ):
            raise ValueError("classes must contain distinct supported traffic classes")

    @classmethod
    def load(cls, path: Path) -> Self:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("configuration must be a YAML mapping")
        if "classes" in data:
            if not isinstance(data["classes"], list):
                raise ValueError("classes must be a list")
            data["classes"] = tuple(TrafficClass(c) for c in data["classes"])
        if (
            data.get("tracking") is False
            and {"max_missed", "max_distance"} & data.keys()
        ):
            raise ValueError("association options require tracking")
        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError(f"invalid configuration: {exc}") from exc
