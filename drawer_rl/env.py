"""Gymnasium environment: Kinova Gen3 Lite opens the top drawer of a cabinet.

Everything configurable lives in ``configs/*.yaml``:
  robot.yaml  - joint / actuator / site names, start pose, gripper limits
  drawer.yaml - cabinet, drawer, slide and handle dimensions / physics
  scene.yaml  - table, robot and drawer placement, physics options
  task.yaml   - control mode, observations, reward weights, randomisation

Observations are built from a plain "state dict" in the ROBOT BASE frame by
``build_observation`` so the exact same function can be fed real-robot data
(Kortex feedback + ZED 2 handle pose) at deployment time.
"""
from __future__ import annotations

import contextlib
import math

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from . import drawer_builder as DB
from .config import load_env_config
from .controller import DeltaController, rot_z
from .kinematics import TCP, orientation_from_axes, rotation_error, solve_ik
from .base_controller import ScriptedBase
from .rewards import DrawerReward
from .scene_builder import build_model

OBS_SIZES = {
    "joint_pos": 6, "joint_vel": 6, "gripper_pos": 1, "tcp_pos": 3, "tcp_rot6d": 6,
    "handle_pos": 3, "handle_to_tcp": 3, "drawer_axis": 3, "drawer_opening": 1,
    # controller state (identical on the real robot, see drawer_rl/controller.py)
    "target_lead": 3, "target_yaw": 1,
    # v9: handle position and drawer axis seen from the gripper (TCP frame) -- what the fingers must line up with
    "handle_in_tcp": 3, "axis_in_tcp": 3,
    # v9d residual mode: the base controller's action this step (task frame, n_act values) and its phase (one-hot)
    "base_phase": 4,
}
VISION_KEYS = ("handle_pos", "drawer_axis", "drawer_opening")     # measured by the camera on the real robot
_VEC_KEYS = ("tcp_pos", "handle_pos", "drawer_axis", "target_lead")   # vectors turned into the task frame


def build_observation(state: dict, include: list[str], last_action: np.ndarray) -> np.ndarray:
    """Flat observation vector from a robot-base-frame state dict.

    Required keys: joint_pos, joint_vel, gripper_pos, tcp_pos, tcp_rot (3x3),
    handle_pos, drawer_axis, drawer_opening.  Re-use this on the real robot.

    ``state["task_yaw"]`` (rad, v9; absent = 0): the observation is expressed in the TASK frame, the base frame turned
    about joint 1 by the drawer's bearing.  Positions and directions are turned by -task_yaw and joint 1 is given
    relative to it, so a drawer at any bearing looks the same to the policy (the arm is symmetric about joint 1).
    """
    yaw = float(state.get("task_yaw", 0.0) or 0.0)
    if yaw:
        Rt = rot_z(yaw).T                                  # base -> task
        s = dict(state)
        for k in _VEC_KEYS:
            if k in s:
                s[k] = Rt @ np.asarray(s[k], float)
        s["tcp_rot"] = Rt @ np.asarray(state["tcp_rot"], float)
        q = np.array(state["joint_pos"], float, copy=True)
        q[0] = (q[0] - yaw + math.pi) % (2 * math.pi) - math.pi
        s["joint_pos"] = q
        state = s
    parts = []
    for k in include:
        if k == "tcp_rot6d":
            parts.append(state["tcp_rot"][:, :2].T.reshape(-1))
        elif k == "handle_to_tcp":
            parts.append(state["handle_pos"] - state["tcp_pos"])
        elif k == "handle_in_tcp":
            parts.append(np.asarray(state["tcp_rot"]).T @ (state["handle_pos"] - state["tcp_pos"]))
        elif k == "axis_in_tcp":
            parts.append(np.asarray(state["tcp_rot"]).T @ np.asarray(state["drawer_axis"], float))
        elif k == "last_action":
            parts.append(last_action)
        elif k == "base_action":           # v9d: already in the task frame (an action), not turned
            parts.append(np.asarray(state["base_action"], np.float32))
        else:
            parts.append(np.atleast_1d(state[k]))
    return np.concatenate(parts).astype(np.float32)


class DrawerEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(self, cfg: dict | None = None, config_paths: dict | None = None,
                 overrides: list[str] | None = None, render_mode: str | None = None, spec_hook=None):
        """``spec_hook(spec)`` may add things to the scene before it is compiled (e.g. the ArUco
        tags and simulated camera used for vision-in-the-loop tests)."""
        super().__init__()
        self.cfg = cfg if cfg is not None else load_env_config(config_paths, overrides)
        self.render_mode = render_mode
        rc, tc = self.cfg["robot"], self.cfg["task"]
        self.rc, self.tc = rc, tc

        self.model, _ = build_model(self.cfg, spec_hook)
        self.data = mujoco.MjData(self.model)
        self._scratch = mujoco.MjData(self.model)
        m = self.model

        # ---------------- indices ----------------
        self.arm_jids = np.array([m.joint(j).id for j in rc["arm_joints"]])
        self.arm_qadr = m.jnt_qposadr[self.arm_jids]
        self.arm_dadr = m.jnt_dofadr[self.arm_jids]
        self.arm_act = np.array([m.actuator(a).id for a in rc["arm_actuators"]])
        g = rc["gripper"]
        self.grip_act = m.actuator(g["actuator"]).id
        self.grip_qadr = m.jnt_qposadr[m.joint(g["joint"]).id]
        self.grip_open, self.grip_closed = g["open_ctrl"], g["closed_ctrl"]
        self.drawer_jid = m.joint(DB.DRAWER_JOINT).id
        self.drawer_qadr = m.jnt_qposadr[self.drawer_jid]
        self.drawer_dadr = m.jnt_dofadr[self.drawer_jid]
        self.handle_site = m.site(DB.HANDLE_SITE).id
        self.cabinet_body = m.body(DB.CABINET_BODY).id
        self.drawer_body = m.body(DB.DRAWER_BODY).id
        self.base_body = m.body(rc["base_body"]).id
        self.tcp = TCP(m, rc["tcp"]["site"], rc["tcp"]["offset"])
        self.approach_idx = "xyz".index(rc["tcp"]["approach_axis"])
        self.finger_idx = "xyz".index(rc["tcp"]["finger_axis"])
        self.side_idx = 3 - self.approach_idx - self.finger_idx
        self.bar_half_len = 0.5 * float(self.cfg["drawer"]["handle"]["length"])

        if rc.get("joint_limits"):
            self.q_limits = np.asarray(rc["joint_limits"], float)
        else:
            self.q_limits = m.jnt_range[self.arm_jids].copy()
        act_lim = m.actuator_ctrlrange[self.arm_act]
        self.q_limits[:, 0] = np.maximum(self.q_limits[:, 0], act_lim[:, 0])
        self.q_limits[:, 1] = np.minimum(self.q_limits[:, 1], act_lim[:, 1])

        # joint torque limits actually enforced by the simulator (joint actuatorfrcrange if set)
        self.arm_torque_limit = np.where(m.jnt_actfrclimited[self.arm_jids],
                                         np.abs(m.jnt_actfrcrange[self.arm_jids]).max(axis=1),
                                         np.abs(m.actuator_forcerange[self.arm_act]).max(axis=1))

        # geom groups for contact checks
        robot_bodies = self._subtree(self.base_body)
        finger_bodies_l = {m.body(b).id for b in g["left_finger_bodies"]}
        finger_bodies_r = {m.body(b).id for b in g["right_finger_bodies"]}
        gb = m.geom_bodyid
        self.handle_geoms = {m.geom(n).id for n in (DB.HANDLE_BAR_GEOM,)}
        self.finger_l_geoms = {i for i in range(m.ngeom) if gb[i] in finger_bodies_l}
        self.finger_r_geoms = {i for i in range(m.ngeom) if gb[i] in finger_bodies_r}
        fingers = self.finger_l_geoms | self.finger_r_geoms
        self.robot_body_geoms = {i for i in range(m.ngeom) if gb[i] in robot_bodies and i not in fingers}
        handle_all = {i for i in range(m.ngeom) if m.geom(i).name.startswith("handle_")}
        self.env_geoms = {i for i in range(m.ngeom)
                          if gb[i] in (self.cabinet_body, self.drawer_body, m.body("table").id)
                          and i not in handle_all}

        # ---------------- base frame ----------------
        mujoco.mj_forward(m, self.data)
        self.base_pos = self.data.xpos[self.base_body].copy()
        self.base_R = self.data.xmat[self.base_body].reshape(3, 3).copy()

        # ---------------- control ----------------
        cc = tc["control"]
        self.n_substeps = max(1, int(round(1.0 / (cc["frequency_hz"] * m.opt.timestep))))
        self.dt = self.n_substeps * m.opt.timestep
        to = cc["target_orientation"]
        R_base = orientation_from_axes(to["approach"], to["finger"], rc["tcp"]["approach_axis"],
                                       rc["tcp"]["finger_axis"])
        self.R_target_nominal = self.base_R @ R_base           # world frame
        # the controller is shared with the real-robot deployment code (drawer_deploy/)
        self.controller = DeltaController(m, cc, self.tcp, self.arm_qadr, self.arm_dadr, self.q_limits,
                                          self.base_pos, self.base_R, self.R_target_nominal, self.dt,
                                          self.grip_open, self.grip_closed,
                                          servo_tau=-m.actuator_biasprm[self.arm_act, 2] / m.actuator_gainprm[self.arm_act, 0])
        self.mode, self.rot_mode = self.controller.mode, self.controller.rot_mode
        self.ws_low, self.ws_high = self.controller.ws_low, self.controller.ws_high
        n_act = self.controller.n_act
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n_act,), dtype=np.float32)

        # ---------------- start pose ----------------
        self.q_start = self._compute_start_q()

        # ---------------- reward / obs ----------------
        ep = tc["episode"]
        self.reward_fn = DrawerReward(tc["reward"], ep["success_opening"])
        self.obs_include = list(tc["observation"]["include"])
        # v9d residual RL: the executed action is base controller + residual_scale x policy action
        # (drawer_rl/base_controller.py; the base reads the same camera-model state the policy observes)
        rcfg = tc.get("residual") or {}
        self.residual = bool(rcfg.get("enabled", False))
        self.residual_scale = float(rcfg.get("scale", 0.5))
        self.base = ScriptedBase(tc, rcfg.get("base")) if self.residual else None
        pg = tc["control"].get("push_guard") or {}
        self._push_guard_cfg = dict(pg) if pg.get("enabled", False) else None     # v11 (see _apply_action)
        self.guard_engaged = False
        self.base_action = np.zeros(n_act, np.float32)
        if self.residual and not all(k in self.obs_include for k in ("base_action", "base_phase")):
            raise ValueError("task.residual.enabled needs base_action and base_phase in observation.include")
        if not self.residual:          # residual off (e.g. --set task.residual.enabled=false): no base entries
            self.obs_include = [k for k in self.obs_include if k not in ("base_action", "base_phase")]
        obs_dim = sum(n_act if k in ("last_action", "base_action") else OBS_SIZES[k] for k in self.obs_include)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

        # nominal values for domain randomisation
        self._nom = {
            "cab_pos": m.body_pos[self.cabinet_body].copy(),
            "cab_quat": m.body_quat[self.cabinet_body].copy(),
            "slide_damp": m.dof_damping[self.drawer_dadr].copy(),
            "slide_fric": m.dof_frictionloss[self.drawer_dadr].copy(),
            "handle_fric": m.geom_friction[list(self.handle_geoms)].copy(),
            "gainprm": m.actuator_gainprm[self.arm_act].copy(),
            "biasprm": m.actuator_biasprm[self.arm_act].copy(),
            "grip_force": m.actuator_forcerange[self.grip_act].copy(),
        }
        # Rail friction that grows with the sideways/vertical load on the handle (audit recommendation 2):
        # a real drawer jams when it is pulled crooked, so wedging the handle must cost pulling force.
        # 0 = rigid, load-independent slide (v1-v7).
        self.side_load_mu = float(self.cfg["drawer"]["top_drawer"]["slide"].get("side_load_friction", 0.0))
        self._slide_fric_ep = float(m.dof_frictionloss[self.drawer_dadr])
        self._side_force = 0.0
        self._renderer = None
        self._viewer = None
        # ---------------- handle geometry (v9: randomised per episode) ----------------
        hcfg = self.cfg["drawer"]["handle"]
        self._handle_geoms = {"bar": m.geom(DB.HANDLE_BAR_GEOM).id, "post_left": m.geom("handle_post_left").id,
                              "post_right": m.geom("handle_post_right").id}
        self._handle_site_id = self.handle_site
        bar_d = hcfg["bar_diameter"] or (hcfg["standoff"] - hcfg["clearance"])
        self.handle_nominal = {"length": float(hcfg["length"]), "bar_diameter": float(bar_d),
                               "clearance": float(hcfg["clearance"])}
        self.handle_dims = dict(self.handle_nominal)
        self.gripper_obs_offset = 0.0                    # v9: per-episode bias of the gripper reading (see _randomize)
        self.vision_yaw_bias = 0.0                       # v9: per-episode cabinet yaw error of the camera model (rad)
        # ---------------- drawer placement ----------------
        r = tc["randomization"]
        self.pcfg = r.get("placement") or {}
        self.placement_mode = self.pcfg.get("mode", "offset")      # offset: v1-v8 | table: v9 (anywhere on the table)
        # v9c: "pregrasp" starts every episode with the open gripper a few cm in front of the MEASURED handle (an IK
        # pose the deploy loop reaches with the Kortex planner, drawer_deploy/twin.py); "fixed": the start pose
        self.start_mode = r.get("start_mode", "fixed")
        if self.start_mode not in ("fixed", "pregrasp"):
            raise ValueError(f"task.randomization.start_mode must be 'fixed' or 'pregrasp', not {self.start_mode!r}")
        if self.placement_mode not in ("offset", "table"):
            raise ValueError(f"task.randomization.placement.mode must be 'offset' or 'table', not {self.placement_mode!r}")
        self.placement = None                            # (theta_deg, r, delta_deg, dz) of the current episode (table)
        self.placement_map = None
        self.arm_map = self.sampler = None
        if self.placement_mode == "table" and self.pcfg.get("arm_map"):
            from .placement import ArmMap, PlacementSampler
            self.arm_map = ArmMap.load(self.pcfg["arm_map"], self.pcfg.get("erode"), self.pcfg.get("min_joint_margin_deg"))
            self.sampler = PlacementSampler(self.arm_map, self.pcfg, self.cfg["drawer"], self.cfg["scene"],
                                            self.q_limits[0])
        # (table mode without an arm map -- building one: placements only through reset(options={"placement": ...}))
        elif r.get("placement_map"):
            from .placement_map import PlacementMap
            self.placement_map = PlacementMap.load(r["placement_map"], r.get("placement_map_erode"))
        if r.get("validate_reachability", False):
            self._validate_reachability()

    # ------------------------------------------------------------------ utils
    def _subtree(self, root: int) -> set[int]:
        m = self.model
        out = {root}
        for b in range(m.nbody):
            p = b
            while p != 0:
                if p == root:
                    out.add(b)
                    break
                p = m.body_parentid[p]
        return out

    def _b2w(self, p):  # robot-base -> world (points)
        return self.base_pos + self.base_R @ p

    def _w2b(self, p):  # world -> robot-base (points)
        return self.base_R.T @ (p - self.base_pos)

    def _compute_start_q(self) -> np.ndarray:
        rc = self.rc
        if rc.get("start_qpos") is not None:
            return np.asarray(rc["start_qpos"], float)
        target = self._b2w(np.asarray(rc["start_tcp_pos"], float))
        q_pref = np.asarray(rc.get("ik_preferred_qpos") or np.zeros(6), float)
        rng = np.random.default_rng(0)
        seeds = [q_pref] + [rng.uniform(self.q_limits[:, 0], self.q_limits[:, 1]) for _ in range(30)]
        best, best_err = None, np.inf
        for seed in seeds:
            self._scratch.qpos[:] = 0
            q, err = solve_ik(self.model, self._scratch, self.tcp, self.arm_qadr, self.arm_dadr, target,
                              self.R_target_nominal, self.q_limits, q_seed=seed, iters=500)
            rot_err = np.linalg.norm(rotation_error(self.tcp.mat(self._scratch), self.R_target_nominal))
            if err > 0.005 or rot_err > 0.05:
                continue
            score = np.linalg.norm(q - q_pref)          # prefer the solution closest to q_pref
            if score < best_err:
                best, best_err = q, score
        if best is None:
            raise RuntimeError(f"start_tcp_pos {rc['start_tcp_pos']} not reachable; "
                               "set robot.start_qpos explicitly or change the target")
        return best

    def set_reward_weights(self, weights: dict) -> None:
        """Training hook (phase-2 penalty ramp, scripts/train.py RewardRamp): change reward term weights."""
        self.reward_fn.set_weights(weights)

    def _near_handle_start(self) -> float | None:
        """Training curriculum (docs/v8_training_diagnosis.md): put the OPEN gripper at a pre-grasp pose,
        ``near_handle_dist_m`` (default 0-5 cm) in front of the handle bar along the drawer axis, +-5 mm off
        sideways / vertically, turned to face the drawer.  The real-arm physics make lucky grasps 4-5x rarer
        than in v6, so from the normal start the grasp was never discovered; from here closing on the bar
        happens often and its value is learned, then carried back to the approach.

        Returns the gripper yaw (rad) on success, None (normal start kept) if the pose is not reachable
        cleanly (IK error, near a joint limit, or contact with the drawer front / an arm contact)."""
        m, d, r = self.model, self.data, self.tc["randomization"]
        rng = self.np_random
        q_normal = d.qpos[self.arm_qadr].copy()
        handle_w = d.site_xpos[self.handle_site].copy()
        axis_w = -d.xmat[self.drawer_body].reshape(3, 3)[:, 0]              # opening direction
        axis_b = self.base_R.T @ axis_w
        # gripper yaw relative to the task frame (v9; the task yaw is 0 for v1-v8)
        yaw = (np.arctan2(-axis_b[1], -axis_b[0]) - self.controller.task_yaw + np.pi) % (2 * np.pi) - np.pi
        yaw = float(np.clip(yaw, -self.controller.max_yaw, self.controller.max_yaw))
        lo, hi = r.get("near_handle_dist_m", [0.0, 0.05])
        side_w = self.base_R @ np.array([-axis_b[1], axis_b[0], 0.0])
        side_w /= max(np.linalg.norm(side_w), 1e-9)
        jit = r.get("near_handle_jitter_m", 0.005)
        target = handle_w + axis_w * rng.uniform(lo, hi) + side_w * rng.uniform(-jit, jit) \
            + self.base_R @ np.array([0.0, 0.0, rng.uniform(-jit, jit)])
        R = self.controller.yaw_rotation(yaw) @ self.controller.R_nominal
        sc = self._scratch
        sc.qpos[:] = d.qpos
        q, err = solve_ik(m, sc, self.tcp, self.arm_qadr, self.arm_dadr, target, R, self.q_limits,
                          q_seed=q_normal, iters=300)
        rot_err = float(np.linalg.norm(rotation_error(self.tcp.mat(sc), R)))
        jr = m.jnt_range[self.arm_jids]
        margin = float(np.degrees(np.min(np.minimum(q - jr[:, 0], jr[:, 1] - q))))
        if err > 0.003 or rot_err > 0.05 or margin < 10.0:
            return None
        d.qpos[self.arm_qadr] = q
        d.ctrl[self.arm_act] = q
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        _, _, bad, finger_bad = self._contacts()
        # fingers touching the handle bar are fine (that is the point); the drawer front or the arm are not
        if bad or finger_bad:
            d.qpos[self.arm_qadr] = q_normal
            d.ctrl[self.arm_act] = q_normal
            mujoco.mj_forward(m, d)
            return None
        return yaw

    # ------------------------------------------------------------ v9c pre-grasp start
    def pregrasp_q(self, handle_b, axis_b, dist: float, side: float = 0.0, up: float = 0.0, yaw_extra: float = 0.0,
                   q_seed=None, qpos=None):
        """Joint pose with the TCP ``dist`` in front of the handle along the drawer's opening direction ``axis_b``
        (robot base frame), ``side`` / ``up`` off that line, the gripper turned to face the drawer (+ ``yaw_extra``)
        within the controller's yaw limit.  Returns (q, gripper yaw relative to the task frame) or None when the IK
        misses (> 3 mm / 0.05 rad) or ends within 10 deg of a joint limit.  The training env and the deploy twin both
        use it, so the real arm is sent to the pose the policy was trained from."""
        c, m = self.controller, self.model
        a = np.array([axis_b[0], axis_b[1], 0.0], float)
        a /= max(np.linalg.norm(a), 1e-9)
        yaw = (math.atan2(-a[1], -a[0]) - c.task_yaw + math.pi) % (2 * math.pi) - math.pi + yaw_extra
        yaw = float(np.clip(yaw, -c.max_yaw, c.max_yaw))
        side_b = np.array([-a[1], a[0], 0.0])
        target_b = np.asarray(handle_b, float) + a * dist + side_b * side + np.array([0.0, 0.0, up])
        R = c.yaw_rotation(yaw) @ c.R_nominal
        sc = self._scratch
        sc.qpos[:] = self.data.qpos if qpos is None else qpos
        seed = sc.qpos[self.arm_qadr].copy() if q_seed is None else np.asarray(q_seed, float)
        q, err = solve_ik(m, sc, self.tcp, self.arm_qadr, self.arm_dadr, self._b2w(target_b), R, self.q_limits,
                          q_seed=seed, iters=300)
        rot_err = float(np.linalg.norm(rotation_error(self.tcp.mat(sc), R)))
        jr = m.jnt_range[self.arm_jids]
        margin = float(np.degrees(np.min(np.minimum(q - jr[:, 0], jr[:, 1] - q))))
        if err > 0.003 or rot_err > 0.05 or margin < 10.0:
            return None
        return q, yaw

    def measured_handle(self):
        """Handle position and opening direction (base frame) as the camera model reports them this episode, without
        the per-frame noise: the per-episode calibration bias and cabinet yaw error (``_vision_measurement``)."""
        d = self.data
        handle = self._w2b(d.site_xpos[self.handle_site])
        axis = self.base_R.T @ (-d.xmat[self.drawer_body].reshape(3, 3)[:, 0])
        if getattr(self, "vision_yaw_bias", 0.0):
            Rb = rot_z(self.vision_yaw_bias)
            ctr = self._w2b(d.xpos[self.cabinet_body])
            handle, axis = ctr + Rb @ (handle - ctr), Rb @ axis
        return handle + getattr(self, "handle_obs_bias", 0.0), axis

    def _pregrasp_start(self, options=None) -> float | None:
        """v9c: put the open gripper at a pre-grasp pose in front of the MEASURED handle.  Distance / offsets / yaw
        error are drawn from ``randomization.pregrasp`` (covering where the real planner move ends: vision error,
        planner tolerance) unless ``options["pregrasp"]`` fixes them (the deploy rehearsal uses the nominal pose).
        Returns the gripper yaw, or None (start pose kept) when the pose is not reachable cleanly."""
        m, d, rng = self.model, self.data, self.np_random
        pg = self.tc["randomization"].get("pregrasp") or {}
        o = dict((options or {}).get("pregrasp") or {})
        jit, yn = float(pg.get("jitter_m", 0.01)), math.radians(float(pg.get("yaw_noise_deg", 4.0)))
        dist = o.get("dist", rng.uniform(*pg.get("dist_m", [0.04, 0.10])))
        side = o.get("side", rng.uniform(-jit, jit))
        up = o.get("up", rng.uniform(-jit, jit))
        yaw_x = o.get("yaw_extra", rng.uniform(-yn, yn))
        handle_b, axis_b = self.measured_handle()
        q_normal = d.qpos[self.arm_qadr].copy()
        res = self.pregrasp_q(handle_b, axis_b, float(dist), float(side), float(up), float(yaw_x), q_seed=q_normal)
        if res is None:
            return None
        q, yaw = res
        d.qpos[self.arm_qadr] = q
        d.ctrl[self.arm_act] = q
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        _, _, bad, finger_bad = self._contacts()
        if bad or finger_bad:
            d.qpos[self.arm_qadr] = q_normal
            d.ctrl[self.arm_act] = q_normal
            mujoco.mj_forward(m, d)
            return None
        return yaw

    def _validate_reachability(self):
        """Kinematic check of the corners of the drawer placement range (fast, no physics)."""
        import itertools

        from .reachability import ReachabilityChecker
        r = self.tc["randomization"]
        if self.placement_mode == "table":
            if self.arm_map is None:
                return
            stale = self.arm_map.check_matches(self.cfg)
            if stale:
                raise ValueError(f"arm map {self.pcfg['arm_map']} was built for different settings "
                                 f"({', '.join(stale)} changed) -- rebuild it with scripts/build_placement_map.py")
            if self.sampler.coverage()["usable_cells"] == 0:
                raise ValueError("no safe drawer placement inside task.randomization.placement fits on the table")
            # spot-check sampled placements kinematically (a stale or wrong map fails most of them)
            ch = ReachabilityChecker(self)
            rng = np.random.default_rng(0)
            bad = [c for c in (ch.check_placement(self.sampler.sample(rng), dynamic=False) for _ in range(4))
                   if not c.feasible]
            if len(bad) >= 2:
                raise ValueError("arm map allows placements the arm cannot open (map out of date?):\n  " +
                                 "\n  ".join(c.summary() for c in bad))
            if bad:
                print("warning: one spot-checked placement failed the kinematic check: " + bad[0].summary(), flush=True)
            return
        dx, dy = r.get("drawer_xy", [0.0, 0.0])
        xs = r.get("drawer_offset_x") or [-dx, dx]
        ys = r.get("drawer_offset_y") or [-dy, dy]
        zs = [-r["drawer_z"], r["drawer_z"]]
        ch = ReachabilityChecker(self)
        if self.placement_map is not None:
            pm = self.placement_map
            stale = pm.check_matches(self.cfg)
            if stale:
                raise ValueError(f"placement map {r['placement_map']} was built for different settings "
                                 f"({', '.join(stale)} changed) -- rebuild it with "
                                 "scripts/check_reachability.py --map")
            frac = pm.safe_fraction(xs, self._yaw_range())
            if frac == 0:
                raise ValueError("no safe placement inside drawer_offset_x x drawer_yaw_range_deg")
            # spot-check random placements the map allows (kinematics, all y/z corners)
            rng = np.random.default_rng(0)
            bad = []
            for _ in range(6):
                x, yw = pm.sample(rng, xs, self._yaw_range())
                bad += [c for c in (ch.check([x, y, z], dynamic=False, yaw_deg=yw)
                                    for y, z in itertools.product(ys, zs)) if not c.feasible]
            self.set_drawer_offset(np.zeros(3), 0.0)
            if bad:
                raise ValueError("placement map allows infeasible placements (map out of date?):\n  " +
                                 "\n  ".join(c.summary() for c in bad[:5]))
            return
        yaws = sorted({*self._yaw_range(), 0.0})
        bad = [c for c in (ch.check([x, y, z], dynamic=False, yaw_deg=yw) for x, y, z, yw in
                           itertools.product(sorted(set(xs)), sorted(set(ys)), sorted(set(zs)), yaws)) if not c.feasible]
        self.set_drawer_offset(np.zeros(3), 0.0)
        if bad:
            raise ValueError("drawer placement range contains placements the arm cannot open:\n  " +
                             "\n  ".join(c.summary() for c in bad) +
                             "\nNarrow task.randomization.drawer_offset_x/_y/drawer_z "
                             "(see scripts/check_reachability.py) or set validate_reachability: false")

    # --------------------------------------------------------------- reset
    def yaw_rotation(self, yaw: float) -> np.ndarray:
        """World-frame rotation by ``yaw`` (rad) about the robot base z axis."""
        return self.controller.yaw_rotation(yaw)

    # controller state, kept as attributes for backwards compatibility
    @property
    def tcp_target(self):
        return self.controller.tcp_target

    @property
    def R_target(self):
        return self.controller.R_target

    @property
    def tcp_yaw(self):
        return self.controller.tcp_yaw

    @property
    def q_target(self):
        return self.controller.q_target

    def sample_drawer_offset(self) -> np.ndarray:
        """Drawer offset (robot base frame, m) from the nominal placement in scene.yaml.

        x/y use ``drawer_offset_x/_y: [min, max]`` if given (asymmetric ranges, e.g. the
        reachable distance band from scripts/check_reachability.py), else +/- ``drawer_xy``.
        """
        r, rng = self.tc["randomization"], self.np_random
        dx, dy = r.get("drawer_xy", [0.0, 0.0])
        ox = rng.uniform(*r["drawer_offset_x"]) if r.get("drawer_offset_x") else rng.uniform(-dx, dx)
        oy = rng.uniform(*r["drawer_offset_y"]) if r.get("drawer_offset_y") else rng.uniform(-dy, dy)
        return np.array([ox, oy, rng.uniform(-r["drawer_z"], r["drawer_z"])])

    def set_drawer_offset(self, off, yaw_deg: float = 0.0):
        """Move the cabinet to nominal + ``off`` (base frame) and rotate it by ``yaw_deg``."""
        m = self.model
        self.drawer_offset = np.asarray(off, float)
        m.body_pos[self.cabinet_body] = self._nom["cab_pos"] + self.base_R @ self.drawer_offset
        dyaw = math.radians(yaw_deg)
        q_yaw = np.array([math.cos(dyaw / 2), 0, 0, math.sin(dyaw / 2)])
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, q_yaw, self._nom["cab_quat"])
        m.body_quat[self.cabinet_body] = out

    def _yaw_range(self):
        r = self.tc["randomization"]
        return r.get("drawer_yaw_range_deg") or [-r.get("drawer_yaw_deg", 0.0), r.get("drawer_yaw_deg", 0.0)]

    # ------------------------------------------------------------ v9: placement anywhere on the table
    @property
    def handle_center_local(self) -> np.ndarray:
        """Closed handle-bar centre in the cabinet frame for the current handle geometry."""
        dc = self.cfg["drawer"]
        geo = DB.drawer_geometry(dc)
        hd = self.handle_dims
        return np.array([-dc["top_drawer"]["front_thickness"] - hd["clearance"] - hd["bar_diameter"] / 2,
                         dc["handle"]["offset_y"], geo["front_center_z"] + dc["handle"]["offset_z"]])

    def set_handle_geometry(self, length: float, bar_diameter: float, clearance: float) -> None:
        """Resize the handle in place (no recompile): bar length, bar (and post) diameter, gap behind the bar.
        The real handle was never measured (looks ~15-16 cm long, the model had 10.5 cm), so v9 randomises it."""
        m = self.model
        dc = self.cfg["drawer"]
        ft = dc["top_drawer"]["front_thickness"]
        self.handle_dims = {"length": float(length), "bar_diameter": float(bar_diameter), "clearance": float(clearance)}
        hc = self.handle_center_local
        r = bar_diameter / 2
        post_len = clearance + r
        sizes = {"bar": (r, length / 2), "post_left": (r, post_len / 2), "post_right": (r, post_len / 2)}
        pos = {"bar": hc,
               "post_left": np.array([-ft - post_len / 2, hc[1] + (length / 2 - r), hc[2]]),
               "post_right": np.array([-ft - post_len / 2, hc[1] - (length / 2 - r), hc[2]])}
        for name, g in self._handle_geoms.items():
            rad, half = sizes[name]
            m.geom_size[g, :2] = [rad, half]
            m.geom_pos[g] = pos[name]
            m.geom_rbound[g] = math.hypot(rad, half)
            m.geom_aabb[g] = [0.0, 0.0, 0.0, rad, rad, half]
        m.site_pos[self._handle_site_id] = hc
        self.bar_half_len = 0.5 * float(length)
        # grasp compliance measures the distance to the graspable part of the bar (half length - post - 1 mm); on the
        # real robot this comes from the measured handle (task.yaml bar_half_length_m)
        if self.controller.compliance_bar_half > 0:
            self.controller.compliance_bar_half = max(0.0, length / 2 - bar_diameter - 0.001)

    def set_placement(self, p: dict) -> None:
        """Put the cabinet at placement ``p`` = {theta_deg, r, delta_deg, dz} (see drawer_rl/placement.py)."""
        from .placement import cabinet_pose
        pos_b, yaw_deg = cabinet_pose(p["theta_deg"], p["r"], p["delta_deg"], p["dz"], self.cfg["drawer"],
                                      self.cfg["scene"], hc=self.handle_center_local)
        m = self.model
        m.body_pos[self.cabinet_body] = self._b2w(pos_b)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (self.base_R @ rot_z(math.radians(yaw_deg))).reshape(-1))
        m.body_quat[self.cabinet_body] = q
        self.placement = {k: float(p[k]) for k in ("theta_deg", "r", "delta_deg", "dz")}
        self.drawer_yaw_deg = float(yaw_deg)
        self.drawer_offset = self._w2b(m.body_pos[self.cabinet_body]) - self._w2b(self._nom["cab_pos"])

    def closed_handle_pos(self) -> np.ndarray:
        """Handle-bar centre (base frame) with the drawer closed, from the cabinet's model pose."""
        m = self.model
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.body_quat[self.cabinet_body])
        return self._w2b(m.body_pos[self.cabinet_body] + R.reshape(3, 3) @ self.handle_center_local)

    def _choose_task_yaw(self, options) -> float:
        """Task-frame yaw (rad) for this episode: the bearing of the closed handle AS THE CAMERA MEASURES IT (per-episode
        calibration bias), plus a small extra error, exactly as the deploy loop computes it from the camera.  0 for the
        v1-v8 placement mode."""
        o = options or {}
        if o.get("task_yaw_deg") is not None:
            return math.radians(float(o["task_yaw_deg"]))
        if self.placement_mode != "table":
            return 0.0
        h = self.closed_handle_pos() + getattr(self, "handle_obs_bias", 0.0)
        yaw = math.atan2(h[1], h[0])
        n = float(self.pcfg.get("theta_noise_deg", 0.0) or 0.0)
        if n:
            yaw += math.radians(self.np_random.uniform(-n, n))
        return yaw

    def set_curriculum(self, **kw) -> None:
        """Training hook (scripts/train.py ScheduleCallback): change curriculum settings while training.
        Keys: start_near_handle_prob, partial_open_prob, placement_breadth."""
        r = self.tc["randomization"]
        for k in ("start_near_handle_prob", "partial_open_prob"):
            if k in kw:
                r[k] = float(kw[k])
        if "placement_breadth" in kw and self.sampler is not None:
            self.sampler.breadth = float(kw["placement_breadth"])
        if kw.get("placement_bin_weights") is not None and self.sampler is not None:      # v9c
            self.sampler.set_bin_weights(kw["placement_bin_weights"])

    def _randomize(self, options=None):
        r, m, rng = self.tc["randomization"], self.model, self.np_random
        options = options or {}
        if self.placement_mode == "table":
            # v9: handle geometry first (it moves the handle centre the placement is defined by), then the placement:
            # anywhere on the table the arm can open the drawer, facing the robot (drawer_rl/placement.py)
            hr = r.get("handle_geometry") or {}
            dims = dict(self.handle_nominal)
            for k in ("length", "bar_diameter", "clearance"):
                if hr.get(k):
                    dims[k] = float(rng.uniform(*hr[k]))
            dims.update(options.get("handle") or {})
            self.set_handle_geometry(**dims)
            p = options.get("placement")
            if p is None and self.sampler is None:
                raise ValueError("no arm map (task.randomization.placement.arm_map): pass reset(options={'placement': ...}) "
                                 "or build one with scripts/build_placement_map.py")
            self.set_placement(dict(p) if p is not None else self.sampler.sample(rng))
        else:
            off = options.get("drawer_offset")
            yaw = options.get("drawer_yaw_deg")
            if off is None and yaw is None and self.placement_map is not None:
                # distance and rotation sampled jointly, only where the arm can physically open the drawer
                off = self.sample_drawer_offset()
                off[0], yaw = self.placement_map.sample(rng, r["drawer_offset_x"], self._yaw_range())
            off = self.sample_drawer_offset() if off is None else np.asarray(off, float)
            yaw = rng.uniform(*self._yaw_range()) if yaw is None else yaw
            self.drawer_yaw_deg = float(yaw)
            self.set_drawer_offset(off, yaw)
        m.dof_damping[self.drawer_dadr] = self._nom["slide_damp"] * rng.uniform(*r["slide_damping_scale"])
        m.dof_frictionloss[self.drawer_dadr] = self._nom["slide_fric"] * rng.uniform(*r["slide_friction_scale"])
        self._slide_fric_ep = float(m.dof_frictionloss[self.drawer_dadr])
        m.geom_friction[list(self.handle_geoms)] = self._nom["handle_fric"] * rng.uniform(*r["handle_friction_scale"])
        s = rng.uniform(*r["actuator_kp_scale"])
        m.actuator_gainprm[self.arm_act, 0] = self._nom["gainprm"][:, 0] * s
        m.actuator_biasprm[self.arm_act, 1] = self._nom["biasprm"][:, 1] * s
        # real grip force is not known precisely: success dropped to 72 % at half force (audit)
        m.actuator_forcerange[self.grip_act] = self._nom["grip_force"] * rng.uniform(*r.get("gripper_force_scale", [1, 1]))
        # constant per-episode error of the observed handle position (vision / calibration bias)
        b = r.get("handle_obs_bias_m", 0.0)
        bd = r.get("handle_obs_bias_drawer_m")
        if bd:
            # v11: the error by direction in the DRAWER frame [along the opening axis, sideways, vertical].  On the
            # real arm it was largest along the axis and in height (lab 2026-11-25: ~1 cm too far at placement 3, the
            # cabinet fit 0.6-1.1 cm low; the camera's steep view turns a height error into a depth error)
            mujoco.mj_kinematics(m, self.data)
            ax = self.base_R.T @ (-self.data.xmat[self.drawer_body].reshape(3, 3)[:, 0])
            ax[2] = 0.0
            ax /= max(float(np.linalg.norm(ax)), 1e-9)
            side = np.cross([0.0, 0.0, 1.0], ax)
            u = rng.uniform(-1.0, 1.0, 3) * np.asarray(bd, float)
            self.handle_obs_bias = u[0] * ax + u[1] * side + np.array([0.0, 0.0, u[2]])
        else:
            self.handle_obs_bias = rng.uniform(-b, b, 3) if b else np.zeros(3)
        # ---- v9 additions (no RNG draw unless configured, so v1-v8 seeds are unchanged) ----
        # the camera model's cabinet yaw error: the measured drawer axis is turned by this all episode, and the handle
        # with it (the v9 vision pipeline estimates the cabinet once, so its errors are constant, not per frame)
        yb = float(r.get("vision_yaw_bias_deg", 0.0) or 0.0)
        self.vision_yaw_bias = math.radians(rng.uniform(-yb, yb)) if yb else 0.0
        # the real gripper reads 0.02 around the handle bar where the simulated one reads ~0.10 (lab 2026-11-19, the thin
        # bar sits deeper in the curved real fingers): the reading the policy and the compliance rule get is
        # (g - offset) / (1 - offset), offset drawn per episode, so the policy cannot rely on the exact on-bar value
        go = r.get("gripper_obs_offset")
        self.gripper_obs_offset = float(rng.uniform(*go)) if go else 0.0
        sl = r.get("side_load_friction")
        self.side_load_mu_ep = float(rng.uniform(*sl)) if (sl and self.side_load_mu) else self.side_load_mu
        ms = r.get("drawer_mass_scale")
        if ms:
            s = float(rng.uniform(*ms))
            m.body_mass[self.drawer_body] = self._nom.setdefault("drawer_mass", float(m.body_mass[self.drawer_body])) * s
            m.body_inertia[self.drawer_body] = self._nom.setdefault("drawer_inertia", m.body_inertia[self.drawer_body].copy()) * s
        # v10: fingertip-on-bar friction (audit S1: the finger geoms kept MuJoCo's default 1.0 and contacts use the
        # LARGER of the two frictions, so handle_friction_scale could never go below 1.0).  Sets the sliding friction of
        # the finger collision geoms AND the bar to one value per episode.  Drawn from its own generator (seeded from
        # the episode seed) so turning it on leaves every other draw of a seeded episode unchanged.
        ff = r.get("finger_friction")
        if ff:
            seed = getattr(self, "_ep_seed", None)
            aux = np.random.default_rng([int(seed), 991]) if seed is not None else rng
            f = float(aux.uniform(*ff))
            idx = [i for i in sorted(self.finger_l_geoms | self.finger_r_geoms)
                   if m.geom_contype[i] or m.geom_conaffinity[i]] + sorted(self.handle_geoms)
            m.geom_friction[idx, 0] = f
            self.finger_friction_ep = f

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d = self.model, self.data
        self._ep_seed = seed
        self._randomize(options)
        mujoco.mj_resetData(m, d)
        # v9 task frame: turned toward the drawer's (measured) bearing; the start pose turns with it (joint 1), so the
        # policy starts every episode in the same pose relative to the drawer.  0 for v1-v8 configs.
        task_yaw = self._choose_task_yaw(options)
        self.controller.set_task_frame(task_yaw)
        noise = self.rc["start_qpos_noise"]
        q0 = self.q_start + self.np_random.uniform(-noise, noise, 6)
        # v10: start_turn_to_drawer false = the arm starts at its fixed home pose (joint 1 not turned toward the drawer),
        # as after the real arm's Home action.  The task frame still faces the drawer.
        if self.rc.get("start_turn_to_drawer", True):
            q0[0] += task_yaw
        q0 = np.clip(q0, self.q_limits[:, 0], self.q_limits[:, 1])
        d.qpos[self.arm_qadr] = q0
        d.ctrl[self.arm_act] = q0
        g = self.grip_open if self.rc["start_gripper"] == "open" else self.grip_closed
        d.ctrl[self.grip_act] = g
        d.qpos[self.grip_qadr] = g
        d.qpos[self.drawer_qadr] = self.np_random.uniform(*self.tc["randomization"]["initial_opening"])
        # training curriculum: some episodes start with the drawer already partly open, as after a grasp that slipped
        # mid-pull.  v8i lost the bar at 6-14 cm in ~3 % of episodes and never re-grasped: it had hardly ever seen a
        # partly open drawer.  No RNG draw when off, so existing seeds are unchanged.
        p_open = float(self.tc["randomization"].get("partial_open_prob", 0.0) or 0.0)
        if p_open > 0 and self.np_random.random() < p_open:
            d.qpos[self.drawer_qadr] = self.np_random.uniform(*self.tc["randomization"].get("partial_open_range", [0.03, 0.13]))
        mujoco.mj_forward(m, d)
        # training curriculum: some episodes start with the open gripper already at the handle
        opt = options or {}
        p_near = float(self.tc["randomization"].get("start_near_handle_prob", 0.0) or 0.0)
        want_near = opt.get("start_near_handle", p_near > 0 and self.np_random.random() < p_near)   # no RNG draw when off
        if self.start_mode == "pregrasp":               # v9c: every episode at a pre-grasp pose (no near-handle draw)
            near_yaw = self._pregrasp_start(opt)
            self.pregrasp_start, self.near_handle_start = near_yaw is not None, False
        else:
            near_yaw = self._near_handle_start() if want_near else None
            self.pregrasp_start, self.near_handle_start = False, near_yaw is not None
        # let the gripper / arm settle
        for _ in range(50):
            mujoco.mj_step(m, d)

        self.controller.reset(d, d.ctrl[self.grip_act])
        if near_yaw is not None:        # the controller's target orientation must match the turned gripper
            self.controller.tcp_yaw = near_yaw
            self.controller.R_target = self.controller.yaw_rotation(near_yaw) @ self.controller.R_nominal
        r = self.tc["randomization"]
        # camera latency / dropouts for the drawer observation (see _obs)
        lo, hi = r.get("vision_delay_steps", [0, 0])
        self._vision_delay = int(self.np_random.integers(lo, hi + 1))
        self._vision_hist, self._vision_last, self._vision_freeze = [], None, 0
        self.last_action = np.zeros(self.action_space.shape, np.float32)
        lo, hi = self.tc["randomization"].get("action_delay_steps", [0, 0])
        self.action_delay = int(self.np_random.integers(lo, hi + 1))
        self._action_queue = [np.zeros(self.action_space.shape, np.float32)] * self.action_delay
        self.prev_opening = self._opening()
        self.prev_tcp = self.tcp.pos(d).copy()
        self._side_force = 0.0
        if self.side_load_mu:
            self.model.dof_frictionloss[self.drawer_dadr] = self._slide_fric_ep
        self.steps = 0
        self.success_count = 0
        self.succeeded = False          # latched once the drawer was held open long enough
        self._steps_since_success = 0   # v11: the over-pull penalty counts only until the deploy loop would let go
        self.reflex = False             # torque reflex fired this step (control.torque_reflex)
        self.n_reflex = 0
        self._torque_high_steps = 0     # consecutive steps with a joint at its limit (episode.torque_abort)
        self.torque_aborted = False
        self.joint_aborted = False      # a joint came within episode.joint_margin_abort_deg of its limit
        if self.base is not None:
            self.base.reset()
        state = self._task_state(self.last_action, self.last_action)
        self.reward_fn.reset(state)
        return self._obs(state), self._info(state, {})

    # ---------------------------------------------------------------- step
    def _apply_action(self, a: np.ndarray):
        d = self.data
        c = self.controller
        # drawer as the deploy loop sees it: the camera-model estimate the policy was last given (noise, bias,
        # delay, dropouts); the true pose for configs without grasp_compliance.measured_inputs
        vis = self._vision_last
        if vis is None:                                      # no observation made yet: the true pose
            vis = {"handle_pos": self._w2b(d.site_xpos[self.handle_site]),
                   "drawer_axis": self.base_R.T @ (-d.xmat[self.drawer_body].reshape(3, 3)[:, 0])}
        axis_meas_b = vis["drawer_axis"]
        self.reflex = False
        if c.torque_reflex:                                  # same rule as the deploy safety layer's RELAX verdict
            frac = np.abs(d.qfrc_actuator[self.arm_dadr]) / self.arm_torque_limit   # what the arm reports now
            if float(frac.max()) >= c.torque_relax_fraction:
                a = c.reflex_relax(d, a, axis_meas_b)
                self.reflex = True
                self.n_reflex += 1
        if c.compliance_enabled:                             # same engagement rule as the deploy loop
            grip = self.gripper_reading()                    # what the robot reports (v9: per-episode bias)
            if c.compliance_measured:
                handle_b, axis_b = vis["handle_pos"], axis_meas_b
            else:
                handle_b = self._w2b(d.site_xpos[self.handle_site])
                axis_b = self.base_R.T @ (-d.xmat[self.drawer_body].reshape(3, 3)[:, 0])
            c.update_compliance(grip, self._w2b(self.tcp.pos(d)), handle_b, axis_b)
        # v11: the deploy push guard in training too (same code, controller.push_guard), on the camera estimate the
        # deploy loop would have: the hand stops stop_depth_m before the bar instead of driving into the drawer face
        self.guard_engaged = False
        if self._push_guard_cfg:
            a, self.guard_engaged = c.push_guard(a, self._w2b(self.tcp.pos(d)), vis["handle_pos"], axis_meas_b,
                                                 self._push_guard_cfg)
        q_target, grip = self.controller.step(a, d)
        d.ctrl[self.arm_act] = q_target
        d.ctrl[self.grip_act] = grip

    @contextlib.contextmanager
    def raw_actions(self):
        """Within this block step() executes the given action as is, without adding the base controller (v9d):
        for the scripted controller, demonstrations and tests that drive the controller directly."""
        prev, self.residual = self.residual, False
        try:
            yield self
        finally:
            self.residual = prev

    def compose_action(self, policy_action) -> np.ndarray:
        """The action sent to the controller: the policy's own (v1-v9c), or base + scale x residual (v9d)."""
        a = np.clip(np.asarray(policy_action, np.float32), -1.0, 1.0)
        if not self.residual:
            return a
        return np.clip(self.base_action + self.residual_scale * a, -1.0, 1.0).astype(np.float32)

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1.0, 1.0)      # the policy's action (v9d: the residual)
        self.executed_action = self.compose_action(a)
        # simulated control latency (camera + network on the real robot): the action
        # chosen now is executed `action_delay` steps later
        self._action_queue.append(self.executed_action)
        self._apply_action(self._action_queue.pop(0))
        try:
            self.advance_physics()
        except mujoco.FatalError:  # pragma: no cover
            pass
        self.steps += 1
        unstable = not np.all(np.isfinite(self.data.qpos))

        state = self._task_state(a, self.last_action)
        self._side_force = state["handle_force_perp"]
        reward, terms = self.reward_fn(state)
        ep = self.tc["episode"]
        opened = state["opening"] >= ep["success_opening"]
        if ep.get("success_requires_grasp", False):
            opened = opened and state["grasped"]       # hooking / pushing does not count
        self.success_count = self.success_count + 1 if opened else 0
        success = self.success_count >= ep["success_hold_steps"]
        self.succeeded |= success
        if self.succeeded:
            self._steps_since_success += 1
        # the deploy safety layer's torque abort (drawer_deploy/safety.py): t - t_first_high >= seconds ends it
        ta = ep.get("torque_abort") or {}
        if ta.get("enabled", False):
            high = float(state["torque_frac"].max()) >= float(ta.get("fraction", 0.98))
            self._torque_high_steps = self._torque_high_steps + 1 if high else 0
            self.torque_aborted = (self._torque_high_steps - 1) * self.dt >= float(ta.get("seconds", 1.0)) - 1e-9
        # ... and its joint-limit abort: a joint closer than this to its limit ends the attempt
        jm = ep.get("joint_margin_abort_deg")
        self.joint_aborted = bool(jm is not None and state["joint_margin"] < np.radians(float(jm)))
        terminated = bool((success and ep["terminate_on_success"]) or unstable or self.torque_aborted
                          or self.joint_aborted)
        truncated = self.steps >= ep["max_steps"]
        if unstable:
            reward = -10.0
            mujoco.mj_resetData(self.model, self.data)
        elif (self.torque_aborted or self.joint_aborted) and not self.succeeded:
            # v9b: an abort is not a free exit (see reward.penalty_total_cap); a success already latched keeps its
            # reward, as the deploy loop has declared it by then
            reward -= float(ep.get("abort_penalty", 0.0))

        self.prev_opening = state["opening"]
        self.prev_tcp = state["tcp_pos_w"]
        self.last_action = a
        info = self._info(state, terms)
        info["is_success"] = bool(self.succeeded)
        info["torque_abort"] = bool(self.torque_aborted)
        info["joint_limit_abort"] = bool(self.joint_aborted)
        if self.residual:
            info["base_phase"] = self.base.phase
            info["residual_abs"] = float(np.mean(np.abs(a)))
        obs = self._obs(state)
        return obs, reward, terminated, truncated, info

    def advance_physics(self) -> None:
        """One control period of world physics: the slide's rail friction follows the sideways handle load of the
        previous period (``side_load_friction``), then the substeps.  The deploy rehearsal backend
        (drawer_deploy/backends/sim.py) runs this too, followed by ``handle_side_load()``; it used to call mj_step
        alone, so the rehearsal drawer never jammed when pulled crooked (docs/v8_torque_saturation.md)."""
        mu = getattr(self, "side_load_mu_ep", self.side_load_mu)
        if mu:                     # rail friction from last step's sideways handle load
            self.model.dof_frictionloss[self.drawer_dadr] = self._slide_fric_ep + mu * self._side_force
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

    def handle_side_load(self) -> float:
        """Sideways + vertical load (N) the fingers put on the handle bar now (the state's ``handle_force_perp``)."""
        gl, gr, _, _ = self._contacts()
        return self._handle_loads(gl or gr)[1]

    # ------------------------------------------------------------ state/obs
    def _opening(self) -> float:
        return float(self.data.qpos[self.drawer_qadr])

    def gripper_true(self) -> float:
        """Gripper opening from the physics, 0 closed .. 1 open."""
        d = self.data
        return float((d.qpos[self.grip_qadr] - self.grip_closed) / (self.grip_open - self.grip_closed))

    def gripper_reading(self) -> float:
        """What the robot would report: v9 maps the true opening g to (g - offset) / (1 - offset) with a per-episode
        offset, covering the real gripper's lower reading around the bar (0.02 vs the simulated ~0.10)."""
        g, o = self.gripper_true(), self.gripper_obs_offset
        return float(np.clip((g - o) / (1.0 - o), 0.0, 1.0)) if o else g

    def _contacts(self):
        grasp_l = grasp_r = bad = finger_bad = False
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            for a, b in ((g1, g2), (g2, g1)):
                if a in self.handle_geoms:
                    grasp_l |= b in self.finger_l_geoms
                    grasp_r |= b in self.finger_r_geoms
                if b in self.env_geoms:
                    if a in self.robot_body_geoms:
                        bad = True
                    elif a in self.finger_l_geoms or a in self.finger_r_geoms:
                        finger_bad = True       # fingers on the drawer front / cabinet / table
        return grasp_l, grasp_r, bad, finger_bad

    def _impact_force(self) -> float:
        """v10: total contact force (N) between the robot (body and fingers) and the cabinet, the drawer front or the
        table -- everything it can bump into except the handle.  How HARD it hits, not only whether it touches."""
        d, f6, total = self.data, np.zeros(6), 0.0
        robot = self.robot_body_geoms | self.finger_l_geoms | self.finger_r_geoms
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 in robot and c.geom2 in self.env_geoms) or (c.geom2 in robot and c.geom1 in self.env_geoms):
                mujoco.mj_contactForce(self.model, d, i, f6)
                total += abs(float(f6[0]))
        return total

    def _handle_force(self) -> np.ndarray:
        """Net contact force (world frame, N) the fingers apply to the handle bar."""
        m, d = self.model, self.data
        F = np.zeros(3)
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if g1 in self.handle_geoms or g2 in self.handle_geoms:
                other = g2 if g1 in self.handle_geoms else g1
                if other in self.finger_l_geoms or other in self.finger_r_geoms:
                    mujoco.mj_contactForce(m, d, i, f6)
                    fw = c.frame.reshape(3, 3).T @ f6[:3]          # contact force on geom2 (normal: geom1 -> geom2)
                    F += fw if g2 in self.handle_geoms else -fw
        return F

    def _handle_loads(self, touching: bool) -> tuple[float, float]:
        """(pull along the drawer opening axis, sideways + vertical load) in N, from the finger contacts on the bar."""
        if not touching:
            return 0.0, 0.0
        open_axis_w = -self.data.xmat[self.drawer_body].reshape(3, 3)[:, 0]
        F = self._handle_force()
        F_par = float(F @ open_axis_w)
        return F_par, float(np.linalg.norm(F - F_par * open_axis_w))

    def _task_state(self, action, prev_action) -> dict:
        d = self.data
        tcp_w = self.tcp.pos(d).copy()
        R_tcp = self.tcp.mat(d)
        handle_w = d.site_xpos[self.handle_site].copy()
        open_axis_w = -d.xmat[self.drawer_body].reshape(3, 3)[:, 0]  # drawer opens along its -x
        gl, gr, bad, finger_bad = self._contacts()
        rcfg = self.tc["reward"]
        both = rcfg.get("grasp_requires_both_fingers", True)
        gripper_pos = (d.qpos[self.grip_qadr] - self.grip_closed) / (self.grip_open - self.grip_closed)
        touching = (gl and gr) if both else (gl or gr)
        # a real grasp = touching the bar AND the gripper actually closed on it
        grasped = touching and gripper_pos <= rcfg.get("grasp_max_gripper_open", 1.0)
        opening = self._opening()
        F_par, F_perp = self._handle_loads(gl or gr)
        # handle bar between the finger pads (optional shaping terms enclose / close_on_bar).  Kept at 12 mm in front
        # of the bar under the push guard too: widening it to 20 mm (audit 2026-11-29 fix, reverted) paid the closing
        # reward for the shallow fingertip grasp that slips on heavy drawers (docs/v11.md "Result").
        rel = R_tcp.T @ (handle_w - tcp_w)
        bar_enclosed = bool(abs(rel[self.approach_idx]) < 0.012 and abs(rel[self.finger_idx]) < 0.012
                            and abs(rel[self.side_idx]) < self.bar_half_len - 0.012)
        tau_frac = np.abs(d.qfrc_actuator[self.arm_dadr]) / self.arm_torque_limit
        q = d.qpos[self.arm_qadr]
        jr = self.model.jnt_range[self.arm_jids]
        joint_margin = float(np.min(np.minimum(q - jr[:, 0], jr[:, 1] - q)))   # rad, negative = past the limit
        return {
            "joint_margin": joint_margin,
            "joint_guard": float(self.controller.guard_correction),   # v9d: joint speed the joint guard removed
            # v9: the observation is built in the task frame turned by this (0 for v1-v8)
            "task_yaw": self.controller.task_yaw,
            "gripper_pos_true": gripper_pos,
            # controller state: how far the target leads the hand (a lead that persists while the
            # hand is blocked means the arm is pushing) and the commanded gripper yaw
            "target_lead": self.controller.lead(d),
            "target_yaw": self.controller.tcp_yaw,
            # world-frame quantities for the reward
            "handle_force_par": F_par,                                   # pulling force along the drawer axis
            "handle_force_perp": F_perp,                                 # sideways + vertical
            "torque_frac": tau_frac,                                     # |joint torque| / limit, per joint
            "tcp_pos_w": tcp_w,
            "tcp_vel": (tcp_w - self.prev_tcp) / self.dt,
            "tcp_to_handle_dist": float(np.linalg.norm(handle_w - tcp_w)),
            "approach_axis": R_tcp[:, self.approach_idx],
            "open_axis": open_axis_w,
            "grasped": grasped,
            "bar_enclosed": bar_enclosed,
            "bad_contact": bad,
            "finger_bad_contact": finger_bad,
            "impact_force": self._impact_force(),                        # v10: N, robot against cabinet/drawer/table
            "dt": self.dt,
            "opening": opening,
            # v11: the real deploy loop releases the handle success_hold_s (0.5 s) after success; after that the
            # simulated hold only creeps the drawer open (~0.7 cm/s), which the real arm never does
            "overpull_active": (not getattr(self, "succeeded", False))
            or getattr(self, "_steps_since_success", 0) < int(self.tc["reward"].get("overpull_window_steps", 10)),
            "prev_opening": self.prev_opening,
            "action": action,
            "prev_action": prev_action,
            # robot-base-frame quantities for the observation
            "joint_pos": d.qpos[self.arm_qadr].copy(),
            "joint_vel": d.qvel[self.arm_dadr].copy(),
            "gripper_pos": self.gripper_reading() if self.gripper_obs_offset else gripper_pos,
            "tcp_pos": self._w2b(tcp_w),
            "tcp_rot": self.base_R.T @ R_tcp,
            "handle_pos": self._w2b(handle_w),
            "drawer_axis": self.base_R.T @ open_axis_w,
            "drawer_opening": opening,
        }

    def _vision_measurement(self, s: dict) -> dict:
        """What the camera pipeline would report this step: noise + calibration bias, then the
        per-episode latency and occasional dropouts (value frozen for a few steps, as when a
        tag is hidden).  Real vision is never instantaneous; training with it keeps the policy
        from relying on perfectly fresh drawer measurements."""
        noise, r, rng = self.tc["observation"]["noise"], self.tc["randomization"], self.np_random
        handle, axis = np.asarray(s["handle_pos"], float), np.asarray(s["drawer_axis"], float)
        if self.vision_yaw_bias:          # v9: the camera's cabinet estimate is turned by a constant error
            Rb = rot_z(self.vision_yaw_bias)
            c = self._w2b(self.data.xpos[self.cabinet_body])
            handle, axis = c + Rb @ (handle - c), Rb @ axis
        meas = {
            "handle_pos": handle + getattr(self, "handle_obs_bias", 0.0)
            + rng.normal(0, noise.get("handle_pos", 0.0) or 0.0, 3),
            "drawer_opening": s["drawer_opening"] + rng.normal(0, noise.get("drawer_opening", 0.0) or 0.0),
        }
        axis = axis + rng.normal(0, noise.get("drawer_axis", 0.0) or 0.0, 3)
        meas["drawer_axis"] = axis / max(np.linalg.norm(axis), 1e-9)
        self._vision_hist.append(meas)
        self._vision_hist = self._vision_hist[-(self._vision_delay + 1):]
        if self._vision_freeze > 0 and self._vision_last is not None:
            self._vision_freeze -= 1
            return self._vision_last
        delivered = self._vision_hist[0]                       # the measurement from `delay` steps ago
        if self._vision_last is not None and rng.random() < r.get("vision_dropout_prob", 0.0):
            lo, hi = r.get("vision_dropout_steps", [2, 6])
            self._vision_freeze = int(rng.integers(lo, hi + 1))
        self._vision_last = delivered
        return delivered

    def _obs(self, state: dict) -> np.ndarray:
        noise = self.tc["observation"]["noise"]
        s = dict(state)
        s.update(self._vision_measurement(s))
        for k, std in noise.items():
            if std and k in s and k not in VISION_KEYS:
                s[k] = s[k] + self.np_random.normal(0, std, np.shape(s[k]))
        if self.base is not None:            # v9d: the base controller acts on exactly what the policy observes
            self.base_action = self.base.act(s)
            s["base_action"], s["base_phase"] = self.base_action, self.base.phase_onehot()
        self.measured_state = s
        obs = build_observation(s, self.obs_include, self.last_action)
        # never hand NaN/inf to the learner (would poison VecNormalize and the replay buffer)
        return np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

    def _info(self, state: dict, terms: dict) -> dict:
        info = {"opening": state["opening"], "dist": state["tcp_to_handle_dist"],
                "near_handle_start": bool(getattr(self, "near_handle_start", False)),
                "pregrasp_start": bool(getattr(self, "pregrasp_start", False)),
                "grasped": bool(state["grasped"]), "bad_contact": bool(state["bad_contact"]),
                "impact_force": float(state["impact_force"]),
                "finger_bad_contact": bool(state["finger_bad_contact"]),
                "handle_force_perp": state["handle_force_perp"], "handle_force_par": state["handle_force_par"],
                "max_torque_frac": float(state["torque_frac"].max()),
                "torque_reflex": bool(getattr(self, "reflex", False)),
                "push_guard": bool(getattr(self, "guard_engaged", False))}
        if self.placement is not None:          # v9: where the drawer is (for per-placement evaluation)
            info.update({f"placement_{k}": v for k, v in self.placement.items()})
            info["handle_length"] = self.handle_dims["length"]
        info.update({f"r_{k}": float(v) for k, v in terms.items()})
        return info

    # -------------------------------------------------------------- render
    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer as mj_viewer
                self._viewer = mj_viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
            return None
        rcfg = self.cfg["scene"]["render"]
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, rcfg["height"], rcfg["width"])
            self._cam = mujoco.MjvCamera()
            c = rcfg["camera"]
            self._cam.lookat[:] = self._b2w(np.asarray(c["lookat"]))
            self._cam.distance, self._cam.azimuth, self._cam.elevation = c["distance"], c["azimuth"], c["elevation"]
        self._renderer.update_scene(self.data, self._cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
