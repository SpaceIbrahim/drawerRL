"""Parse the ZED factory calibration file ``SN<serial>.conf``.

Download it from https://www.stereolabs.com/developers/calib/?SN=<serial>
(or find it in /usr/local/zed/settings/ once the SDK has run).  Lets the UVC
(no-SDK) source use factory intrinsics for the raw, unrectified left image.
"""
from __future__ import annotations

import configparser

import numpy as np

from ..config import resolve_path
from .intrinsics import CameraIntrinsics

_RES = {"2K": (2208, 1242), "FHD": (1920, 1080), "HD": (1280, 720), "VGA": (672, 376)}


def load_zed_conf(path, resolution: str = "HD", eye: str = "LEFT") -> CameraIntrinsics:
    p = resolve_path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    cp = configparser.ConfigParser()
    cp.read(p)
    sec = f"{eye}_CAM_{resolution}"
    if sec not in cp:
        raise KeyError(f"section [{sec}] not in {path}; available: {cp.sections()}")
    s = cp[sec]
    g = lambda k: float(s.get(k, 0.0))  # noqa: E731
    K = np.array([[g("fx"), 0, g("cx")], [0, g("fy"), g("cy")], [0, 0, 1]])
    dist = np.array([g("k1"), g("k2"), g("p1"), g("p2"), g("k3")])
    w, h = _RES[resolution]
    return CameraIntrinsics(K, dist, w, h, f"zed_conf:{sec}")
