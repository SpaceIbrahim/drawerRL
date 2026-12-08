"""Any USB camera through OpenCV.  The ZED 2 enumerates as a UVC webcam that
delivers a side-by-side stereo frame; we keep the left half (no depth)."""
from __future__ import annotations

import time

import cv2

from .base import CameraSource, Frame
from .intrinsics import CameraIntrinsics
from .zed_conf import load_zed_conf


class UvcCamera(CameraSource):
    name = "uvc"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._cap = None
        self._intr = None
        self._idx = 0

    def _load_intrinsics(self, w: int, h: int) -> CameraIntrinsics:
        c = self.cfg
        if c.get("zed_conf_file"):
            intr = load_zed_conf(c["zed_conf_file"], c.get("zed_conf_resolution", "HD"))
        else:
            intr = CameraIntrinsics.load(c["intrinsics_file"])
        if (intr.width, intr.height) != (w, h):
            intr = intr.scaled(w, h)
        return intr

    def open(self):
        c = self.cfg
        self._cap = cv2.VideoCapture(c["device"])
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, c["width"])
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c["height"])
        self._cap.set(cv2.CAP_PROP_FPS, c["fps"])
        if not self._cap.isOpened():
            raise RuntimeError(f"could not open video device {c['device']}")
        ok, img = self._cap.read()
        if not ok:
            raise RuntimeError("camera opened but returned no frame")
        h, w = img.shape[:2]
        if c.get("side_by_side", False):
            w //= 2
        self._w, self._h = w, h
        try:
            self._intr = self._load_intrinsics(w, h)
        except FileNotFoundError:
            self._intr = None   # allowed while running intrinsic calibration

    def read(self) -> Frame | None:
        ok, img = self._cap.read()
        if not ok:
            return None
        if self.cfg.get("side_by_side", False):
            img = img[:, : img.shape[1] // 2]
        self._idx += 1
        return Frame(img, time.time(), self._intr, None, self._idx)

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def intrinsics(self) -> CameraIntrinsics:
        if self._intr is None:
            raise RuntimeError("no intrinsics for the UVC camera: run calibrate_intrinsics.py or set zed_conf_file")
        return self._intr
