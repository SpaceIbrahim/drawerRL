"""Read-only robot interface used by calibration and the policy bridge.

Nothing here commands motion -- jog the arm with the Kinova web app / joystick
during calibration.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass

import numpy as np

from ..geometry import Transform


@dataclass
class RobotState:
    joint_pos: np.ndarray          # rad (6)
    joint_vel: np.ndarray          # rad/s (6)
    gripper_pos: float             # 0 = closed, 1 = open
    T_base_tool: Transform         # pose of the controller's tool frame in the base frame
    timestamp: float


class RobotStateProvider(abc.ABC):
    def __init__(self, tool_to_tcp: Transform | None = None):
        self.T_tool_tcp = tool_to_tcp or Transform.identity()

    @abc.abstractmethod
    def connect(self) -> None: ...

    @abc.abstractmethod
    def disconnect(self) -> None: ...

    @abc.abstractmethod
    def get_state(self) -> RobotState: ...

    def get_tcp_pose(self) -> Transform:
        """TCP (as defined for the RL policy) in the robot base frame."""
        return self.get_state().T_base_tool @ self.T_tool_tcp

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.disconnect()


def make_robot(cal_cfg: dict) -> RobotStateProvider:
    rc = cal_cfg["robot"]
    t = Transform.from_dict(rc.get("tool_to_tcp", {}))
    if rc["interface"] == "kortex":
        from .kortex import KortexStateProvider
        return KortexStateProvider(rc, t)
    if rc["interface"] == "manual":
        from .manual import ManualStateProvider
        return ManualStateProvider(t)
    raise ValueError(f"unknown robot interface {rc['interface']}")
