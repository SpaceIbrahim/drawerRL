"""Kinematic twin: the MuJoCo model of the arm, driven by MEASURED joint angles.

It gives the deploy loop exactly what the simulator gave the policy during training:
TCP pose by forward kinematics (same frames, same TCP offset), the Jacobian for the
controller, and the controller's own state.  Nothing here uses simulated physics.
Using the twin instead of the Kortex tool pose removes a whole class of frame-convention
mistakes: the only thing that has to match is the joint-angle convention, and
scripts/real/check_kinematics.py verifies that.
"""
from __future__ import annotations

import mujoco
import numpy as np

from drawer_rl.env import DrawerEnv

from .backends.base import ArmState


class Twin:
    def __init__(self, env_cfg: dict):
        self.env = DrawerEnv(cfg=env_cfg)
        self.cfg = env_cfg
        self.m, self.d = self.env.model, self.env.data
        self.controller = self.env.controller
        self.dt = self.env.dt
        self.q_start = self.env.q_start                 # start pose in the task frame (task yaw 0)
        self.q_limits = self.env.q_limits
        self._jr = self.m.jnt_range[self.env.arm_jids]
        # v9 policies work in a frame turned toward the drawer (drawer_deploy/placement.py)
        self.uses_task_frame = self.env.placement_mode == "table"
        # v9c policies start at a pre-grasp pose in front of the measured handle (task.randomization.start_mode)
        self.uses_pregrasp = getattr(self.env, "start_mode", "fixed") == "pregrasp"

    # ------------------------------------------------------------ task frame (v9)
    def set_task_yaw(self, yaw: float) -> None:
        """Turn the controller's task frame to the drawer's bearing (rad).  Call before ``reset``."""
        self.controller.set_task_frame(float(yaw))

    @property
    def task_yaw(self) -> float:
        return self.controller.task_yaw

    def start_q(self, drawer=None) -> np.ndarray:
        """The start pose for the current task frame: the training start pose turned about joint 1.  v9c: the
        pre-grasp pose in front of the measured handle when the policy was trained from one and ``drawer`` is given
        (falls back to the turned start pose if the drawer is not visible or the IK misses)."""
        q = self.q_start.copy()
        if self.cfg["robot"].get("start_turn_to_drawer", True):     # v10: false = the fixed home pose, not turned
            q[0] += self.task_yaw
        if self.uses_pregrasp and drawer is not None and getattr(drawer, "valid", False):
            g = self.pregrasp_q(drawer, q_seed=q)
            if g is not None:
                return g
        return q

    def pregrasp_q(self, drawer, q_seed=None):
        """v9c: the joint pose the arm is sent to (Kortex planner) before the policy runs: the open gripper
        ``pregrasp.deploy_dist_m`` (default: the middle of the trained ``dist_m`` range) in front of the measured
        handle, facing the drawer.  None if it is not reachable cleanly."""
        pg = self.cfg["task"]["randomization"].get("pregrasp") or {}
        lo, hi = pg.get("dist_m", [0.04, 0.10])
        dist = float(pg.get("deploy_dist_m", (lo + hi) / 2))
        if q_seed is None:
            q_seed = self.q_start.copy()
            q_seed[0] += self.task_yaw
        qpos = self.d.qpos.copy()
        qpos[self.env.arm_qadr] = q_seed
        res = self.env.pregrasp_q(np.asarray(drawer.handle_pos, float), np.asarray(drawer.drawer_axis, float), dist,
                                  q_seed=q_seed, qpos=qpos)
        return None if res is None else res[0]

    def sync(self, arm: ArmState) -> None:
        e = self.env
        self.d.qpos[e.arm_qadr] = arm.q
        self.d.qvel[e.arm_dadr] = arm.dq
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def reset(self, arm: ArmState) -> None:
        self.sync(arm)
        e = self.env
        self.controller.reset(self.d, e.grip_closed + arm.gripper_pos * (e.grip_open - e.grip_closed))
        if self.uses_pregrasp:          # as the training env: the target orientation keeps the turned gripper
            c = self.controller
            yaw = float(np.clip(c.measured_yaw(self.d), -c.max_yaw, c.max_yaw))
            c.tcp_yaw, c.R_target = yaw, c.yaw_rotation(yaw) @ c.R_nominal

    # ------------------------------------------------------------ quantities
    def tcp_pos(self) -> np.ndarray:
        """TCP position in the robot base frame (m)."""
        return self.env._w2b(self.env.tcp.pos(self.d))

    def tcp_rot(self) -> np.ndarray:
        return self.env.base_R.T @ self.env.tcp.mat(self.d)

    def joint_margin_deg(self) -> float:
        q = self.d.qpos[self.env.arm_qadr]
        return float(np.degrees(np.min(np.minimum(q - self._jr[:, 0], self._jr[:, 1] - q))))

    def occluder_boxes(self, inflate_m: float = 0.015) -> list:
        """One box per arm link (8 corners, robot base frame) at the synced joint angles, for masking the arm out of
        the camera image (drawer_vision/estimation/occlusion.py).  Fingers are drawn at their modelled opening; the
        inflation covers that and the camera's lag behind the arm."""
        from drawer_vision.estimation.occlusion import arm_boxes, arm_geom_ids
        if not hasattr(self, "_occl_gids"):
            self._occl_gids = arm_geom_ids(self.env)
        return arm_boxes(self.env, inflate_m, self._occl_gids, self.d)

    def to_world_dir(self, v_base: np.ndarray) -> np.ndarray:
        return self.env.base_R @ np.asarray(v_base, float)

    def robot_state(self, arm: ArmState) -> dict:
        """Robot-side entries of the policy's state dict (see drawer_rl.env.build_observation)."""
        return {
            "joint_pos": arm.q.copy(), "joint_vel": arm.dq.copy(), "gripper_pos": float(arm.gripper_pos),
            "tcp_pos": self.tcp_pos(), "tcp_rot": self.tcp_rot(),
            "target_lead": self.controller.lead(self.d), "target_yaw": self.controller.tcp_yaw,
            "task_yaw": self.controller.task_yaw,        # v9: build_observation turns everything into the task frame
        }
