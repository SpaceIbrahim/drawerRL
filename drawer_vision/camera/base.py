"""Common interface for every camera source."""
from __future__ import annotations

import abc
from dataclasses import dataclass

import numpy as np

from .intrinsics import CameraIntrinsics


@dataclass
class Frame:
    image: np.ndarray                 # HxWx3 BGR uint8 (OpenCV convention)
    timestamp: float                  # seconds
    intrinsics: CameraIntrinsics
    depth: np.ndarray | None = None   # HxW float32 metres (NaN where invalid), aligned to `image`
    index: int = 0

    @property
    def gray(self) -> np.ndarray:
        import cv2
        return cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)


class CameraSource(abc.ABC):
    """Open / read / close.  Use as a context manager."""

    name = "camera"

    @abc.abstractmethod
    def open(self) -> None: ...

    @abc.abstractmethod
    def read(self) -> Frame | None:
        """Next frame, or None if no frame is available (end of a recording / timeout)."""

    @abc.abstractmethod
    def close(self) -> None: ...

    @property
    @abc.abstractmethod
    def intrinsics(self) -> CameraIntrinsics: ...

    @property
    def has_depth(self) -> bool:
        return False

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()
