"""Intrinsic calibration with a ChArUco board (or a plain checkerboard: cfg pattern: checkerboard).

Only needed for the UVC (no-SDK) source -- the ZED SDK already gives factory
intrinsics for its rectified images.  Capture 15-30 views of the board at
different distances, tilts (up to ~45 deg) and positions covering the whole image.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..camera.intrinsics import CameraIntrinsics
from ..markers.dictionary import get_dictionary


@dataclass
class CharucoView:
    corners: np.ndarray     # Nx1x2
    ids: np.ndarray         # Nx1


class CharucoCalibrator:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.checker = cfg.get("pattern", "charuco") == "checkerboard"
        if self.checker:
            self.pattern_size = (int(cfg["inner_cols"]), int(cfg["inner_rows"]))
            g = np.mgrid[0:self.pattern_size[0], 0:self.pattern_size[1]].T.reshape(-1, 2)
            self.obj_grid = np.column_stack([g * float(cfg["square_size"]), np.zeros(len(g))]).astype(np.float32)
        else:
            d = get_dictionary(cfg["dictionary"])
            self.board = cv2.aruco.CharucoBoard((cfg["squares_x"], cfg["squares_y"]), cfg["square_size"],
                                                cfg["marker_size"], d)
            self.detector = cv2.aruco.CharucoDetector(self.board)
        self.views: list[CharucoView] = []
        self.image_size = None

    def detect(self, image) -> CharucoView | None:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.image_size = gray.shape[::-1]
        if self.checker:                    # the whole board must be visible
            ok, corners = cv2.findChessboardCornersSB(gray, self.pattern_size, flags=cv2.CALIB_CB_EXHAUSTIVE)
            if not ok:
                return None
            return CharucoView(corners.reshape(-1, 1, 2).astype(np.float32),
                               np.arange(len(corners)).reshape(-1, 1))
        ch_corners, ch_ids, _, _ = self.detector.detectBoard(gray)
        if ch_ids is None or len(ch_ids) < self.cfg["min_corners"]:
            return None
        return CharucoView(ch_corners, ch_ids)

    def add(self, image) -> bool:
        v = self.detect(image)
        if v is not None:
            self.views.append(v)
        return v is not None

    def coverage(self) -> float:
        """Fraction of a 4x4 image grid touched by detected corners (want > 0.8)."""
        if not self.views or self.image_size is None:
            return 0.0
        w, h = self.image_size
        cells = set()
        for v in self.views:
            for (x, y) in v.corners.reshape(-1, 2):
                cells.add((min(3, int(4 * x / w)), min(3, int(4 * y / h))))
        return len(cells) / 16

    def calibrate(self, source: str = "charuco") -> tuple[CameraIntrinsics, float, np.ndarray]:
        if len(self.views) < self.cfg["min_views"]:
            raise RuntimeError(f"need >= {self.cfg['min_views']} good views, have {len(self.views)}")
        obj, img = [], []
        for v in self.views:
            if self.checker:
                obj.append(self.obj_grid)
                img.append(v.corners)
                continue
            o, i = self.board.matchImagePoints(v.corners, v.ids)
            obj.append(o)
            img.append(i)
        rms, K, dist, rvecs, tvecs, _, _, per_view = cv2.calibrateCameraExtended(
            obj, img, self.image_size, None, None)
        w, h = self.image_size
        intr = CameraIntrinsics(K, dist.reshape(-1), w, h, source,
                                {"rms_px": float(rms), "n_views": len(self.views), "coverage": self.coverage()})
        return intr, float(rms), per_view.reshape(-1)
