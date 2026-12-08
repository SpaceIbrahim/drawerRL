"""What the deploy loop needs from a robot, real or simulated."""
from __future__ import annotations

import abc
from dataclasses import dataclass

import numpy as np


@dataclass
class ArmState:
    q: np.ndarray                    # joint positions, rad, wrapped to [-pi, pi] (MJCF / URDF convention)
    dq: np.ndarray                   # joint velocities, rad/s
    gripper_pos: float               # 0 = closed ... 1 = open
    torque: np.ndarray | None        # joint torques, N*m, MuJoCo sign convention (None if not measured).
    #                                  Kortex reports the OPPOSITE sign (lab 2026-11-17): a Kortex backend
    #                                  must return -1 x the actuator torque.
    t: float                         # seconds (backend clock)


class RobotBackend(abc.ABC):
    """One control period = read() -> command() -> tick()."""

    dt: float                              # control period, s
    torque_limits: np.ndarray | None = None

    @abc.abstractmethod
    def connect(self) -> None: ...

    @abc.abstractmethod
    def read(self) -> ArmState: ...

    @abc.abstractmethod
    def command(self, dq: np.ndarray, gripper_open: float, v: np.ndarray | None = None) -> None:
        """One control period of motion.

        ``dq``: joint target minus measured joints (rad) -- what a POSITION-servo arm (the simulator)
        should apply.  ``v``: joint speeds (rad/s), speed- and acceleration-limited by the controller
        (``DeltaController.joint_speed_command``) -- what a VELOCITY-commanded arm (the real Kortex
        backend: ``SendJointSpeedsCommand``) must send.  Never derive speeds as ``dq / servo_tau``:
        that oscillated on the real arm (lab 2026-11-17).  ``gripper_open``: 0 closed .. 1 open."""

    @abc.abstractmethod
    def tick(self) -> None:
        """Wait for (real) or simulate (sim) the rest of the control period."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Stop all motion now.  Must be safe to call at any time, repeatedly."""

    def close(self) -> None:
        self.stop()

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()
