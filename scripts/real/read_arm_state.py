#!/usr/bin/env python3
"""Read-only check of the real Gen3 Lite: connect, print its state, disconnect.

Sends NO motion, NO servoing-mode change and NO stop command; it only reads.

    .venv/bin/python scripts/real/read_arm_state.py              # ip from configs/vision/calibration.yaml
    .venv/bin/python scripts/real/read_arm_state.py --ip 192.168.1.10 -u admin -p <password>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from drawer_rl.config import load_yaml  # noqa: E402
from sim2real.real_arm import KortexArm  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ip", default=None)
    ap.add_argument("-u", "--username", default="admin")
    ap.add_argument("-p", "--password", default="admin")
    args = ap.parse_args()
    ip = args.ip or load_yaml(str(ROOT / "configs/vision/calibration.yaml"))["robot"]["ip"]

    from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
    from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
    from kortex_api.autogen.messages import Base_pb2
    from sim2real.kortex_utilities import DeviceConnection

    arm = KortexArm(ip, args.username, args.password)
    arm.Base_pb2 = Base_pb2
    with DeviceConnection.createTcpConnection(ip, args.username, args.password) as router:
        arm.base, arm.base_cyclic, arm.config = BaseClient(router), BaseCyclicClient(router), ControlConfigClient(router)
        n = arm.base.GetActuatorCount().count
        mode = Base_pb2.ServoingMode.Name(arm.base.GetServoingMode().servoing_mode)
        s = arm.read()
        info = arm.info()

    from drawer_vision.robot.kortex import kortex_pose_to_transform
    T_tool = kortex_pose_to_transform(*s.tool_pose)
    tcp_offset = np.asarray(load_yaml(str(ROOT / "configs/robot.yaml"))["tcp"]["offset"], float)
    tcp_pos = T_tool @ tcp_offset
    np.set_printoptions(precision=2, suppress=True)
    print(f"Connected to {ip}: {n} actuators, servoing mode {mode}, arm state {info.get('arm_state')}")
    print(f"Joints (deg)      {np.degrees(s.q)}")
    print(f"Joint speed (deg/s) {np.degrees(s.dq)}")
    print(f"Torque (N*m)      {s.torque}")
    print(f"Gripper (1=open)  {s.gripper:.2f}")
    print(f"Tool pose (m,deg) {np.round(s.tool_pose[:3], 4).tolist()} m | {np.round(s.tool_pose[3:], 2).tolist()} deg")
    print(f"RL TCP (+offset)  {np.round(tcp_pos, 4).tolist()} m  (h_table {(tcp_pos[2] + 0.05) * 100:.2f} cm, r {np.hypot(tcp_pos[0], tcp_pos[1]) * 100:.2f} cm)")
    print(f"Faults            {s.fault or 'none'}")
    print(f"Home action (deg) {info.get('home_action_deg')}")
    print(f"Hard limits       {info.get('hard_limits')}")


if __name__ == "__main__":
    main()
