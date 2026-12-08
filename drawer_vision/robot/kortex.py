"""Kinova Kortex API (Gen3 / Gen3 Lite) -- read-only state access.

Install the Kortex python API wheel from Kinova's GitHub releases
(kortex_api-2.x-py3-none-any.whl) into this venv.  Credentials come from the
environment variables named in calibration.yaml (never stored in the repo).
"""
from __future__ import annotations

import os
import time

import numpy as np
from scipy.spatial.transform import Rotation

from ..geometry import Transform
from .base import RobotState, RobotStateProvider


def kortex_pose_to_transform(x, y, z, theta_x_deg, theta_y_deg, theta_z_deg) -> Transform:
    """Kortex Cartesian pose: metres + extrinsic X-Y-Z Euler angles in degrees."""
    R = Rotation.from_euler("xyz", [theta_x_deg, theta_y_deg, theta_z_deg], degrees=True).as_matrix()
    return Transform(R, np.array([x, y, z], float))


class KortexStateProvider(RobotStateProvider):
    def __init__(self, rcfg: dict, tool_to_tcp: Transform | None = None):
        super().__init__(tool_to_tcp)
        self.rcfg = rcfg
        self._transport = self._router = self._session = None

    def connect(self):
        try:
            from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
            from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
            from kortex_api.autogen.messages import Base_pb2, Session_pb2
            from kortex_api.RouterClient import RouterClient
            from kortex_api.SessionManager import SessionManager
            from kortex_api.TCPTransport import TCPTransport
        except ImportError as e:  # pragma: no cover - hardware dependency
            raise ImportError("kortex_api not installed (see Kinova kortex GitHub releases), "
                              "or set calibration.robot.interface=manual") from e
        user = os.environ.get(self.rcfg["username_env"])
        pwd = os.environ.get(self.rcfg["password_env"])
        if not user or not pwd:
            raise RuntimeError(f"set ${self.rcfg['username_env']} and ${self.rcfg['password_env']} "
                               "to the robot's login before connecting")
        self._transport = TCPTransport()
        self._router = RouterClient(self._transport, RouterClient.basicErrorCallback)
        self._transport.connect(self.rcfg["ip"], int(self.rcfg["port"]))
        info = Session_pb2.CreateSessionInfo()
        info.username, info.password = user, pwd
        info.session_inactivity_timeout = 60000
        info.connection_inactivity_timeout = 2000
        self._session = SessionManager(self._router)
        self._session.CreateSession(info)
        self._Base_pb2 = Base_pb2
        self.base = BaseClient(self._router)
        self.cyclic = BaseCyclicClient(self._router)

    def disconnect(self):
        if self._session is not None:
            try:
                self._session.CloseSession()
            finally:
                self._transport.disconnect()
                self._session = None

    def get_state(self) -> RobotState:
        fb = self.cyclic.RefreshFeedback()
        q = np.radians([a.position for a in fb.actuators])
        dq = np.radians([a.velocity for a in fb.actuators])
        q = (q + np.pi) % (2 * np.pi) - np.pi          # Kortex reports 0..360 deg
        b = fb.base
        T = kortex_pose_to_transform(b.tool_pose_x, b.tool_pose_y, b.tool_pose_z,
                                     b.tool_pose_theta_x, b.tool_pose_theta_y, b.tool_pose_theta_z)
        grip = 0.0
        try:
            grip = 1.0 - fb.interconnect.gripper_feedback.motor[0].position / 100.0   # Kortex Gen3: 0 open .. 100 closed
        except (AttributeError, IndexError):
            # Gen3 Lite reports the gripper via GetMeasuredGripperMovement (0 open .. 1 closed)
            pb2 = getattr(self, "_Base_pb2", None)
            if pb2 is not None and hasattr(self, "base"):
                try:
                    req = pb2.GripperRequest()
                    req.mode = pb2.GRIPPER_POSITION
                    meas = self.base.GetMeasuredGripperMovement(req)
                    if len(meas.finger):
                        grip = 1.0 - float(meas.finger[0].value)
                except Exception:
                    pass
        return RobotState(q[:6], dq[:6], grip, T, time.time())
