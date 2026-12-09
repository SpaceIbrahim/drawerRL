"""Closed-drawer reference + mapping the real drawer placement back into the sim config."""
from __future__ import annotations

import math

import numpy as np

from drawer_rl.drawer_builder import drawer_geometry

from ..calibration.storage import SceneState
from ..geometry import Transform, robust_average_transforms
from ..markers.layout import MarkerLayout


def cabinet_from_closed_front(T_base_front: Transform, layout: MarkerLayout) -> Transform:
    """With the drawer CLOSED, the cabinet pose follows from the drawer-front pose."""
    return T_base_front @ layout.frames.T_cab_front_closed.inv()


def record_closed_reference(front_samples: list[Transform], layout: MarkerLayout, extrinsics_created: str = "",
                            gravity_align: bool = True) -> SceneState:
    """Average many drawer-front poses captured with the drawer closed.

    gravity_align: the cabinet stands on the table, so force its z axis to the base z axis
    (removes small tilt errors from the tag pose; yaw and position are kept).
    """
    T_front, inliers = robust_average_transforms(front_samples)
    T_cab = cabinet_from_closed_front(T_front, layout)
    if gravity_align:
        x = T_cab.R[:, 0].copy()
        x[2] = 0
        x /= np.linalg.norm(x)
        z = np.array([0, 0, 1.0])
        T_cab = Transform(np.column_stack([x, np.cross(z, x), z]), T_cab.t)
    return SceneState(T_cab, extrinsics_created=extrinsics_created,
                      extra={"n_samples": int(len(front_samples)), "n_inliers": int(inliers.sum())})


def _mount(env_cfg: dict | None) -> float:
    """scene.drawer_placement.z is measured from the TABLE top; the base frame sits robot_mount_height above it."""
    return float(env_cfg["scene"]["table"].get("robot_mount_height", 0.0)) if env_cfg else 0.0


def placement_from_cabinet(T_base_cab: Transform, env_cfg: dict | None = None) -> dict:
    """scene.yaml -> drawer_placement values that reproduce the real cabinet pose in sim."""
    yaw = math.degrees(math.atan2(T_base_cab.R[1, 0], T_base_cab.R[0, 0]))
    x, y, z = T_base_cab.t
    z = z + _mount(env_cfg)
    return {"x": round(float(x), 4), "y": round(float(y), 4), "z": round(float(z), 4), "yaw_deg": round(yaw, 2)}


def sim_overrides(T_base_cab: Transform, env_cfg: dict | None = None) -> list[str]:
    return [f"scene.drawer_placement.{k}={v}" for k, v in placement_from_cabinet(T_base_cab, env_cfg).items()]


def nominal_sim_cabinet(env_cfg: dict) -> Transform:
    """Cabinet pose the policy was trained with (scene.yaml)."""
    dp = env_cfg["scene"]["drawer_placement"]
    yaw = math.radians(dp["yaw_deg"])
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    # base frame: the cabinet stands on the table, robot_mount_height below the base (lab 2026-11-19: without this
    # the scene check reported a correctly placed drawer as 5 cm too low)
    return Transform(R, np.array([dp["x"], dp["y"], dp["z"] - _mount(env_cfg)], float))


def nominal_sim_handle(env_cfg: dict) -> np.ndarray:
    return nominal_sim_cabinet(env_cfg) @ drawer_geometry(env_cfg["drawer"])["handle_center_closed"]
