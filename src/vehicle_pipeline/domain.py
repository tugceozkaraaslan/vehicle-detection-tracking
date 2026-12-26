"""Validated values shared by independent processing stages."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite # sayinin sonzuz olup olmadıgini kontrol etmek icin kullanilir
from numbers import Real # sayinin real olup olmadıgını kontrol etmek icin kullanılır

import numpy as np
from numpy.typing import NDArray # bu dizi tipini belirtmek icin kullanılır

Image = NDArray[np.uint8] # Bu satır bir sınıf oluşturmaz. Bir Type Alias, yani tip takma adı oluşturur.


def number(value: float, name: str, minimum: float = 0) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or value < minimum
    ):
        raise ValueError(f"{name} must be finite and >= {minimum}")


def integer(value: int, name: str, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


class TrafficClass(StrEnum):
    CAR = "car"
    TRUCK = "truck"
    BUS = "bus"
    MOTORCYCLE = "motorcycle"
    BICYCLE = "bicycle"
    PERSON = "person"

# frozen = true, sınıfın örneklerinin değiştirilemez olduğunu belirtir.
# # slots = true, sınıfın örneklerinin yalnızca belirtilen alanlara sahip olmasını sağlar ve bellek kullanımını optimize eder.
@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Half-open pixel rectangle in the original image."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        for coordinate in (self.x1, self.y1, self.x2, self.y2):
            number(coordinate, "coordinate")
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError("box requires positive width and height")

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def iou(self, other: "BoundingBox") -> float:
        width = max(0, min(self.x2, other.x2) - max(self.x1, other.x1))
        height = max(0, min(self.y2, other.y2) - max(self.y1, other.y1))
        overlap = width * height
        return overlap / (self.area + other.area - overlap)


@dataclass(frozen=True, slots=True)
class Detection:
    box: BoundingBox
    label: TrafficClass
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.box, BoundingBox) or not isinstance(
            self.label, TrafficClass
        ):
            raise ValueError("expected canonical box and class")
        number(self.confidence, "confidence")
        if self.confidence > 1:
            raise ValueError("confidence exceeds one")


@dataclass(frozen=True, slots=True)
class TrackedObject:
    """Current observation. Missed tracks are retained privately."""

    track_id: int
    detection: Detection
    timestamp: float
    observations: int

    def __post_init__(self) -> None:
        integer(self.track_id, "track_id", 1)
        integer(self.observations, "observations", 1)
        number(self.timestamp, "timestamp")
        if not isinstance(self.detection, Detection):
            raise ValueError("expected Detection")

# frozen = true, sınıfın örneklerinin değiştirilemez olduğunu belirtir.
@dataclass(frozen=True, slots=True, eq=False)
class FrameData:
    image: Image
    index: int
    timestamp: float

    def __post_init__(self) -> None:
        integer(self.index, "index", 0)
        number(self.timestamp, "timestamp")
        if (
            not isinstance(self.image, np.ndarray)
            or self.image.dtype != np.uint8
            or self.image.ndim != 3
            or self.image.shape[2] != 3
            or not self.image.size
        ):
            raise ValueError("expected a nonempty uint8 BGR image")
