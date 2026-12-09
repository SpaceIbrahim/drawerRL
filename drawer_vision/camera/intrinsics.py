"""Camera intrinsics container + YAML I/O."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import load_yaml, resolve_path, save_yaml


@dataclass
class CameraIntrinsics:
    K: np.ndarray                       # 3x3
    dist: np.ndarray                    # OpenCV distortion coefficients (k1 k2 p1 p2 k3 ...)
    width: int
    height: int
    source: str = "unknown"             # where the numbers came from
    meta: dict = field(default_factory=dict)

    @property
    def fx(self): return float(self.K[0, 0])

    @property
    def fy(self): return float(self.K[1, 1])

    @property
    def cx(self): return float(self.K[0, 2])

    @property
    def cy(self): return float(self.K[1, 2])

    @staticmethod
    def from_fov(width: int, height: int, fovy_deg: float, source="fov") -> "CameraIntrinsics":
        fy = (height / 2) / np.tan(np.radians(fovy_deg) / 2)
        K = np.array([[fy, 0, width / 2], [0, fy, height / 2], [0, 0, 1]], float)
        return CameraIntrinsics(K, np.zeros(5), width, height, source)

    def scaled(self, width: int, height: int) -> "CameraIntrinsics":
        """Intrinsics for the same camera at a different resolution."""
        sx, sy = width / self.width, height / self.height
        K = self.K.copy()
        K[0] *= sx
        K[1] *= sy
        return CameraIntrinsics(K, self.dist.copy(), width, height, self.source + "(scaled)", dict(self.meta))

    def to_dict(self) -> dict:
        return {"width": self.width, "height": self.height, "source": self.source,
                "K": self.K.tolist(), "dist": self.dist.reshape(-1).tolist(), "meta": self.meta}

    @staticmethod
    def from_dict(d: dict) -> "CameraIntrinsics":
        return CameraIntrinsics(np.array(d["K"], float), np.array(d["dist"], float), int(d["width"]),
                                int(d["height"]), d.get("source", "file"), d.get("meta", {}))

    def save(self, path):
        save_yaml(self.to_dict(), path)

    @staticmethod
    def load(path) -> "CameraIntrinsics":
        p = resolve_path(path)
        if not p.exists():
            raise FileNotFoundError(f"intrinsics file {p} not found -- run scripts/vision/calibrate_intrinsics.py")
        return CameraIntrinsics.from_dict(load_yaml(p))
