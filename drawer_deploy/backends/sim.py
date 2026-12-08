"""MuJoCo "rehearsal" backend: the physics simulation plays the role of the real arm.

The deploy loop talks to it exactly as it talks to the Kinova (read joints, send a joint
step, wait one period).  It never looks at simulator ground truth -- unless a test asks for it.
"""
from __future__ import annotations

import numpy as np

from drawer_rl.env import DrawerEnv

from .base import ArmState, RobotBackend


class SimBackend(RobotBackend):
    def __init__(self, env_cfg: dict, spec_hook=None, latency_steps: int = 0, joint_noise: float = 0.0,
                 seed: int = 0):
        self.env = DrawerEnv(cfg=env_cfg, spec_hook=spec_hook)
        self.dt = self.env.dt
        self.torque_limits = self.env.arm_torque_limit.copy()
        self.latency_steps = latency_steps
        self.joint_noise = joint_noise
        self.rng = np.random.default_rng(seed)
        self._queue = []
        self._seed = seed
        self._tgt = None          # velocity mode: integrated joint target (the arm's internal position target)

    def connect(self) -> None:
        pass

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        """Start a new attempt: random drawer placement / friction etc. (the env's own randomisation)."""
        self.env.reset(seed=self._seed if seed is None else seed, options=options)
        self._queue = []
        self._tgt = None

    def move_to(self, q: np.ndarray, settle_steps: int = 50) -> None:
        """Put the arm at joint pose ``q`` and let it settle -- stands in for the Kortex planner move the real loop
        makes before an attempt (v9c pre-grasp pose)."""
        import mujoco
        e, d = self.env, self.env.data
        d.qpos[e.arm_qadr] = q
        d.ctrl[e.arm_act] = q
        d.qvel[:] = 0
        mujoco.mj_forward(e.model, d)
        for _ in range(settle_steps):
            mujoco.mj_step(e.model, d)
        self._queue, self._tgt = [], None

    def read(self) -> ArmState:
        e, d = self.env, self.env.data
        q = d.qpos[e.arm_qadr].copy()
        if self.joint_noise:
            q = q + self.rng.normal(0, self.joint_noise, q.shape)
        grip = (d.qpos[e.grip_qadr] - e.grip_closed) / (e.grip_open - e.grip_closed)
        return ArmState(q, d.qvel[e.arm_dadr].copy(), float(grip), d.qfrc_actuator[e.arm_dadr].copy(), float(d.time))

    def command(self, dq: np.ndarray, gripper_open: float, v: np.ndarray | None = None) -> None:
        """With joint speeds ``v`` (v8 velocity actuation) the simulated arm behaves like the real Kortex
        arm: it integrates the (delayed) speed into its own position target.  Applying a delayed ``dq`` on
        top of the CURRENT joints instead counts the motion twice and winds the servo up."""
        e, d = self.env, self.env.data
        self._queue.append((np.asarray(dq, float), float(gripper_open), None if v is None else np.asarray(v, float)))
        if len(self._queue) <= self.latency_steps:           # command still "in transit"
            return
        dq, g, v = self._queue.pop(0)
        q = d.qpos[e.arm_qadr]
        if v is not None and e.controller.actuation == "velocity":
            if self._tgt is None:
                self._tgt = q.copy()
            self._tgt = e.controller.limit_servo_target(self._tgt + v * self.dt, q, v)
            d.ctrl[e.arm_act] = self._tgt
        else:
            d.ctrl[e.arm_act] = np.clip(q + dq, e.q_limits[:, 0], e.q_limits[:, 1])
        d.ctrl[e.grip_act] = e.grip_closed + np.clip(g, 0, 1) * (e.grip_open - e.grip_closed)

    def tick(self) -> None:
        """One control period of the TRAINING world's physics, including the rail friction that grows with the
        sideways handle load.  (mj_step alone left it out: the rehearsal drawer never jammed when pulled crooked.)"""
        e = self.env
        e.advance_physics()
        e._side_force = e.handle_side_load()          # what env.step feeds the next period's rail friction

    def stop(self) -> None:
        e, d = self.env, self.env.data
        d.ctrl[e.arm_act] = d.qpos[e.arm_qadr]               # hold the current pose
        self._tgt = None
        self._queue = []

    # ---------------------------------------------------------- test helpers
    def truth(self) -> dict:
        """Ground truth for scoring a rehearsal (never used by the control loop)."""
        e = self.env
        s = e._task_state(e.last_action, e.last_action)
        return {"opening": s["opening"], "grasped": bool(s["grasped"]), "handle_force_perp": s["handle_force_perp"],
                "handle_force_par": s["handle_force_par"], "max_torque_frac": float(s["torque_frac"].max()),
                "bad_contact": bool(s["bad_contact"]), "finger_bad_contact": bool(s["finger_bad_contact"]),
                "joint_margin_deg": float(np.degrees(s["joint_margin"])),
                # where the handle really is (robot base frame): to score the camera's handle estimate
                "handle_pos": e._w2b(e.data.site_xpos[e.handle_site].copy()),
                "drawer_axis": e.base_R.T @ (-e.data.xmat[e.drawer_body].reshape(3, 3)[:, 0])}
