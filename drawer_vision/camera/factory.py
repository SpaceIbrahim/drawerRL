"""Create the camera source selected in ``configs/vision/camera.yaml``."""
from __future__ import annotations

from .base import CameraSource


def make_camera(vcfg: dict, source: str | None = None) -> CameraSource:
    cam = vcfg["camera"]
    source = source or cam["source"]
    if source == "zed":
        from .zed import ZedCamera
        return ZedCamera(cam["zed"])
    if source == "uvc":
        from .uvc import UvcCamera
        return UvcCamera(cam["uvc"])
    if source == "replay":
        from .replay import ReplayCamera
        return ReplayCamera(cam["replay"])
    if source == "mujoco":
        from .mujoco_sim import MujocoCamera
        return MujocoCamera(vcfg)
    raise ValueError(f"unknown camera source '{source}' (zed | uvc | replay | mujoco)")
