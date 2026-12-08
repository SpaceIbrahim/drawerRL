"""Replay frames recorded with ``scripts/vision/record.py``.

Folder layout:
    intrinsics.yaml
    000000.png  [000000_depth.npy]
    000001.png  ...
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from ..config import resolve_path
from .base import CameraSource, Frame
from .intrinsics import CameraIntrinsics


class ReplayCamera(CameraSource):
    name = "replay"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.root = resolve_path(cfg["path"])
        self._files: list[Path] = []
        self._i = 0
        self._intr = None
        self._last = 0.0

    def open(self):
        if not self.root.exists():
            raise FileNotFoundError(f"recording folder {self.root} not found")
        self._files = sorted(p for p in self.root.glob("*.png") if not p.stem.endswith("_depth"))
        if not self._files:
            raise FileNotFoundError(f"no .png frames in {self.root}")
        self._intr = CameraIntrinsics.load(self.root / "intrinsics.yaml")
        self._i = 0

    def read(self) -> Frame | None:
        if self._i >= len(self._files):
            if not self.cfg.get("loop", True):
                return None
            self._i = 0
        fps = self.cfg.get("fps") or 0
        if fps:
            wait = self._last + 1.0 / fps - time.time()
            if wait > 0:
                time.sleep(wait)
        self._last = time.time()
        f = self._files[self._i]
        self._i += 1
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        dp = f.with_name(f.stem + "_depth.npy")
        depth = np.load(dp) if dp.exists() else None
        return Frame(img, self._last, self._intr, depth, self._i)

    def close(self):
        pass

    @property
    def intrinsics(self) -> CameraIntrinsics:
        return self._intr

    @property
    def has_depth(self) -> bool:
        return bool(self._files) and self._files[0].with_name(self._files[0].stem + "_depth.npy").exists()
