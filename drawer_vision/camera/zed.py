"""Stereolabs ZED 2 via the official SDK (``pyzed``).

Install: ZED SDK from stereolabs.com, then run its ``get_python_api.py`` inside
this venv.  The SDK gives rectified images, factory intrinsics and depth.
"""
from __future__ import annotations

import time

import numpy as np

from .base import CameraSource, Frame
from .intrinsics import CameraIntrinsics


class ZedCamera(CameraSource):
    name = "zed"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._cam = None
        self._intr = None
        self._img = None
        self._dep = None
        self._idx = 0

    def open(self):
        try:
            import pyzed.sl as sl
        except ImportError as e:  # pragma: no cover - depends on hardware SDK
            raise ImportError(
                "pyzed not found. Install the ZED SDK and run "
                "`python /usr/local/zed/get_python_api.py` with this venv's python, "
                "or set camera.source=uvc to use the ZED as a plain webcam.") from e
        self.sl = sl
        c = self.cfg
        init = sl.InitParameters()
        init.camera_resolution = getattr(sl.RESOLUTION, c["resolution"])
        init.camera_fps = int(c["fps"])
        init.coordinate_units = sl.UNIT.METER
        init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE   # x right, y down, z forward = OpenCV
        init.depth_mode = getattr(sl.DEPTH_MODE, c["depth_mode"])
        init.depth_minimum_distance = c["depth_min_m"]
        init.depth_maximum_distance = c["depth_max_m"]
        if c.get("svo_file"):
            init.set_from_svo_file(str(c["svo_file"]))
        elif c.get("serial_number"):
            init.set_from_serial_number(int(c["serial_number"]))
        self._cam = sl.Camera()
        err = self._cam.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED open failed: {err}")
        self._use_depth = c["depth_mode"] != "NONE"
        self._rt = sl.RuntimeParameters()
        self._img = sl.Mat()
        self._dep = sl.Mat()

        info = self._cam.get_camera_information()
        cal = info.camera_configuration.calibration_parameters.left_cam
        res = info.camera_configuration.resolution
        K = np.array([[cal.fx, 0, cal.cx], [0, cal.fy, cal.cy], [0, 0, 1]], float)
        self._intr = CameraIntrinsics(K, np.zeros(5), res.width, res.height, "zed_sdk_rectified",
                                      {"serial": int(info.serial_number), "model": str(info.camera_model)})

    def read(self) -> Frame | None:
        sl = self.sl
        if self._cam.grab(self._rt) != sl.ERROR_CODE.SUCCESS:
            return None
        self._cam.retrieve_image(self._img, sl.VIEW.LEFT)
        bgr = np.ascontiguousarray(self._img.get_data()[:, :, :3])
        depth = None
        if self._use_depth:
            self._cam.retrieve_measure(self._dep, sl.MEASURE.DEPTH)
            depth = np.array(self._dep.get_data(), dtype=np.float32)
            depth[~np.isfinite(depth)] = np.nan
        ts = self._cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds() * 1e-9 or time.time()
        self._idx += 1
        return Frame(bgr, ts, self._intr, depth, self._idx)

    def close(self):
        for attr in ("_img", "_dep"):
            mat = getattr(self, attr, None)
            if mat is not None:
                try:
                    mat.free()
                except Exception:
                    pass
                setattr(self, attr, None)
        if self._cam is not None:
            self._cam.close()
            self._cam = None

    @property
    def intrinsics(self) -> CameraIntrinsics:
        if self._intr is None:
            raise RuntimeError("open() the camera first")
        return self._intr

    @property
    def has_depth(self) -> bool:
        return self.cfg["depth_mode"] != "NONE"
