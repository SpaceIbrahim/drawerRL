"""Cartesian / joint delta controller shared by the simulator AND the real robot.

The policy outputs normalised actions in [-1, 1].  This class turns them into a
joint-position target for the next control period:

    action -> TCP target (accumulated, never further than ``lead`` from the measured
              TCP) -> damped-least-squares IK step -> joint target q + dq

Two actuation models (``control.actuation``):

* ``position`` (v1-v7): the IK step dq becomes a joint target q + dq for MuJoCo's position servos.
* ``velocity`` (v8+): the controller outputs JOINT SPEEDS, like the real Kortex joint-speed
  interface: feedforward (the target's motion this step) + low-gain feedback (``velocity_kp`` x the
  target lead), limited per joint in speed AND acceleration (``joint_max_accel``, the Gen3 Lite's
  Kortex limits).  The sim integrates the speed into its servo target, as Kortex does internally.
  This is the model the mirror tool validated on the real arm (0.1-0.3 deg from sim, lab
  2026-11-17); the old ``dq / servo_tau`` speed mapping oscillated on joints 2-3 there.
  On the real arm ``joint_speed_command()`` returns the speed to send.

Because sim and real use this one class, the hidden controller state (target lead, target yaw,
gripper command, commanded speed) is identical in both and can be shown to the policy.

Task frame (v9, ``set_task_frame``): the base frame turned about its z axis (joint 1) by ``task_yaw``, the bearing
of the drawer.  Cartesian actions, the gripper yaw, the nominal orientation and the workspace box are all expressed
in it, so a policy trained in this frame sees the same problem for a drawer at any bearing (the arm is symmetric
about joint 1).  task_yaw = 0 (the default) is the v1-v8 behaviour.

``data`` must hold the MEASURED joint positions with kinematics up to date
(mj_kinematics + mj_comPos, or mj_forward / mj_step).
"""
from __future__ import annotations

import math

import numpy as np

from .kinematics import TCP, dls_step, rotation_error, rotvec_to_mat

_ROT_MODES = {False: None, None: None, True: "full", "full": "full", "yaw": "yaw"}


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class DeltaController:
    def __init__(self, model, control_cfg: dict, tcp: TCP, arm_qadr, arm_dadr, q_limits: np.ndarray,
                 base_pos: np.ndarray, base_R: np.ndarray, R_nominal: np.ndarray, dt: float,
                 grip_open: float, grip_closed: float, servo_tau: np.ndarray | None = None):
        self.m, self.cc, self.tcp = model, control_cfg, tcp
        self.arm_qadr, self.arm_dadr, self.q_limits = arm_qadr, arm_dadr, q_limits
        self.base_pos, self.base_R, self.R_nominal, self.dt = base_pos, base_R, R_nominal, dt
        self.grip_open, self.grip_closed = grip_open, grip_closed
        cc = control_cfg
        self.mode = cc["mode"]
        if self.mode == "ee_delta":
            self.rot_mode = _ROT_MODES[cc["ee_rotation_actions"]]
            self.n_act = 3 + {None: 0, "yaw": 1, "full": 3}[self.rot_mode] + 1
        elif self.mode == "joint_delta":
            self.rot_mode = None
            self.n_act = len(arm_qadr) + 1
        else:
            raise ValueError(f"unknown control mode {self.mode}")
        # workspace box in the TASK frame (base-frame units, origin at the robot base); see clip_to_workspace
        self.ws_low_t = np.asarray(cc["workspace"]["low"], float)
        self.ws_high_t = np.asarray(cc["workspace"]["high"], float)
        self.ws_low = base_pos + base_R @ self.ws_low_t            # world, task yaw 0 (kept for old callers)
        self.ws_high = base_pos + base_R @ self.ws_high_t
        self.R_nominal0 = R_nominal.copy()                          # nominal TCP orientation at task yaw 0 (world)
        self.task_yaw = 0.0                                         # rad, see set_task_frame
        self.R_task = base_R.copy()                                 # world <- task frame
        self.max_lead = cc.get("ee_target_lead_steps", 1.5) * cc["ee_max_step"]
        self.max_yaw = math.radians(cc.get("ee_max_yaw_deg", 30.0))
        # Joint speed limit (rad/s, scalar or one per joint); None = unlimited (older configs).
        # A joint step dq is followed at a speed of about dq / servo_tau: in simulation servo_tau is
        # the position servo's time constant (kv / kp); on the real arm the deploy code sends
        # dq / servo_tau as the joint-speed command.  So |dq| <= limit * servo_tau caps both.
        self.servo_tau = np.full(len(arm_qadr), dt) if servo_tau is None else np.asarray(servo_tau, float)
        jms = cc.get("joint_max_speed")
        self.joint_max_speed = None if jms is None else np.broadcast_to(np.asarray(jms, float), (len(arm_qadr),)).copy()
        # actuation model (see module docstring).  Configs without the key (v1-v7 runs) keep "position".
        self.actuation = cc.get("actuation", "position")
        if self.actuation not in ("position", "velocity"):
            raise ValueError(f"control.actuation must be 'position' or 'velocity', not {self.actuation!r}")
        jma = cc.get("joint_max_accel")
        self.joint_max_accel = None if jma is None else np.broadcast_to(np.asarray(jma, float), (len(arm_qadr),)).copy()
        self.velocity_kp = float(cc.get("velocity_kp", 2.0))          # 1/s, feedback on the target lead
        self.servo_max_lag = float(cc.get("servo_max_lag", 0.1))      # rad, sim servo target vs measured q
        # rad: keep the servo target within this margin of where a joint moving at its COMMANDED speed would be
        # (q + servo_tau * v).  The real arm tracks its commanded joint speed (lab 2026-11-17: speed 1.00 x); a
        # target that ran up to servo_max_lag ahead of a blocked joint made the sim joint snap at 5-15x the
        # commanded speed when the contact released (TCP spikes 0.8-1.2 m/s).  None = off (v8 run 1 / phases 1-2).
        m = cc.get("servo_lead_margin")
        self.servo_lead_margin = None if m is None else float(m)
        # Cap the TCP speed that the commanded JOINT speeds produce at the policy's own limit (ee_max_step / dt =
        # 0.25 m/s, the real arm's Cartesian limit).  Kortex does not apply its Cartesian limit to joint-speed
        # commands, and the lead feedback + yaw correction could ask for more.  False = off (v8 phases 1-2).
        self.cap_tcp_speed = bool(cc.get("cap_tcp_speed", False))
        self.max_tcp_speed = float(cc["ee_max_step"]) / dt
        # Grasp compliance (2026-11-18, docs/v8_grasp_compliance.md): while the gripper is closed on the handle the
        # arm is soft ACROSS the drawer axis: the commanded motion keeps only its component along the axis, the
        # gripper yaw is not driven, and every step the lead / servo push across the axis (and into the drawer) is
        # released (relax with keep_axis), so the drawer guides the hand instead of the arm wedging the handle.
        # The same rule runs in training and in the deploy loop.  Absent / disabled = off (v1-v8 phases 1-2).
        gc = cc.get("grasp_compliance") or {}
        self.compliance_enabled = bool(gc.get("enabled", False))
        self.compliance_max_open = float(gc.get("max_gripper_open", 0.6))
        self.compliance_max_dist = float(gc.get("max_dist_m", 0.03))
        # Distance is measured to the graspable bar SEGMENT (handle centre +/- this, horizontal and across the drawer
        # axis), not to the handle centre.  With 0 (the first rule) a grasp ~2 cm off-centre along the bar left
        # compliance off: 20 % of held steps, 30 N side load and 78 % of them torque-saturated (2026-11-18).
        self.compliance_bar_half = float(gc.get("bar_half_length_m", 0.0))
        # Training env: decide engagement from the camera-model handle / axis estimate (noise, bias, delay), exactly
        # what the deploy loop has, instead of the true pose.  False = true pose (runs up to v8c).
        self.compliance_measured = bool(gc.get("measured_inputs", False))
        # Approach guard (2026-11-18): while the hand is not holding the bar, the commanded TCP speed is capped by a
        # braking envelope in the distance to the bar, v <= sqrt(v_contact^2 + 2 a_brake (d - d_contact)), so the arm
        # can always slow to v_contact by the time a fingertip can touch the drawer.  Joint acceleration limits (the
        # real arm's) need 0.5-1 s to stop a joint moving 7-20 deg/s; meanwhile a fingertip pressed on the drawer
        # front kept joint 1 at its torque limit and the deploy safety layer aborted (v8d: 4 % of episodes).  Uses
        # the handle estimate passed to update_compliance (camera in deploy), so it needs grasp_compliance enabled.
        ag = cc.get("approach_guard") or {}
        self.guard_enabled = bool(ag.get("enabled", False))
        self.guard_v_contact = float(ag.get("v_contact", 0.04))
        self.guard_a_brake = float(ag.get("a_brake", 0.08))
        self.guard_d_contact = float(ag.get("d_contact", 0.015))
        self.bar_dist = np.inf                                        # TCP to handle bar (m), from update_compliance
        self.grip_reading = 1.0                                       # gripper opening (0 closed, 1 open), likewise
        self.comply_axis = None                                       # world unit vector while engaged
        # Torque reflex: the deploy safety layer's RELAX rule (drawer_deploy/safety.py, torque_relax_fraction) run in
        # training too.  When a joint reaches this fraction of its torque limit the arm stops pushing: the target is
        # pulled back onto the hand and only the motion along the drawer axis is kept (reflex_relax).  Before this
        # the policy never saw the reflex the real-arm loop applies.  Absent / disabled = off (runs up to v8c).
        tr = cc.get("torque_reflex") or {}
        self.torque_reflex = bool(tr.get("enabled", False))
        self.torque_relax_fraction = float(tr.get("relax_fraction", 0.85))
        # Joint guard (v9d): no joint motion TOWARD a limit closer than start_deg; the allowed speed toward it falls
        # linearly to zero at stop_deg (above the deploy safety layer's 5 deg abort).  Runs in training and in the
        # deploy loop alike.  It replaces the training-time joint-limit abort as the thing that keeps joints away
        # from their limits: an abort is an exit the policy can choose (sac_v9 / v9c drove the elbow into it,
        # docs/v9c_research.md), a guard is not.  guard_correction = joint speed removed this step (rad/s).
        jg = cc.get("joint_guard") or {}
        self.jguard_enabled = bool(jg.get("enabled", False))
        self.jguard_start = math.radians(float(jg.get("start_deg", 12.0)))
        self.jguard_stop = math.radians(float(jg.get("stop_deg", 7.0)))
        self.guard_correction = 0.0
        # Depth limit (2026-11-25, deploy push guard): (point_w, open_axis_w unit, min_depth m) or None.  The TCP TARGET
        # may not go deeper than min_depth in front of point_w along open_axis_w (positive = toward the robot), and
        # the velocity feedforward loses its component into the drawer once clamped.  Trimming only the action (the
        # old guard) left the lead / servo target to carry the hand up to 2 cm past the stop into a closed drawer.
        self.depth_limit = None
        self.depth_brake_a = 0.03
        # Push guard while grasp compliance is on: brake toward the floor too (see _depth_floor).  Clamping the target
        # alone doesn't stop the hand's momentum: closed fingers starting 4 cm out coasted 6-9 mm past the stop without
        # it, 2 mm short with it; v10 deploy rehearsal 81.3 vs 78.0 % really opened (docs/AUDIT_2026-11-29_FIXES.md 7)
        self.depth_brake_comply = True
        self.relax_deadband = 0.0                                     # rad; deploy sets it (deploy.yaml control)
        self.v_cmd = np.zeros(len(arm_qadr))                          # joint speed sent this step (rad/s)
        self._unwind = np.zeros(len(arm_qadr))                        # relax(): servo-target correction (rad)
        self.q_cmd = np.zeros(len(arm_qadr))                          # integrated speed = sim servo target
        self.tcp_target = np.zeros(3)
        self.R_target = R_nominal.copy()
        self.tcp_yaw = 0.0
        self.q_target = np.zeros(len(arm_qadr))
        self.grip_cmd = grip_open

    # ------------------------------------------------------------- task frame
    def set_task_frame(self, yaw: float) -> None:
        """Turn the task frame to ``yaw`` (rad about the base z axis, the drawer's bearing).  Call before ``reset``:
        actions, the gripper yaw (``tcp_yaw``), the nominal orientation and the workspace box follow it."""
        self.task_yaw = float(yaw)
        self.R_task = self.base_R @ rot_z(self.task_yaw)
        self.R_nominal = self.yaw_rotation(self.task_yaw) @ self.R_nominal0

    def to_task(self, v_b) -> np.ndarray:
        """Base-frame vector -> task frame."""
        return rot_z(self.task_yaw).T @ np.asarray(v_b, float)

    def from_task(self, v_t) -> np.ndarray:
        """Task-frame vector -> base frame."""
        return rot_z(self.task_yaw) @ np.asarray(v_t, float)

    def clip_to_workspace(self, p_w: np.ndarray) -> np.ndarray:
        """Clip a world point to the workspace box (defined in the task frame)."""
        p_t = self.R_task.T @ (np.asarray(p_w, float) - self.base_pos)
        return self.base_pos + self.R_task @ np.clip(p_t, self.ws_low_t, self.ws_high_t)

    def in_workspace(self, p_b: np.ndarray, margin: float = 0.0) -> bool:
        """Is a BASE-frame point inside the workspace box (+ margin)?"""
        p_t = self.to_task(p_b)
        return bool(np.all(p_t >= self.ws_low_t - margin) and np.all(p_t <= self.ws_high_t + margin))

    # ------------------------------------------------------------------ state
    def update_compliance(self, gripper_open: float, tcp_b: np.ndarray, handle_b: np.ndarray,
                          axis_b: np.ndarray) -> bool:
        """Engage grasp compliance when the gripper is closed on the handle (base-frame inputs: what both the
        simulator and the real robot measure).  Returns whether it is engaged."""
        self.bar_dist = self.bar_distance(tcp_b, handle_b, axis_b)
        self.grip_reading = float(gripper_open)
        engaged = (self.compliance_enabled and gripper_open <= self.compliance_max_open
                   and self.bar_dist <= self.compliance_max_dist)
        if engaged:
            ax = self.base_R @ np.asarray(axis_b, float)
            self.comply_axis = ax / max(np.linalg.norm(ax), 1e-9)
        else:
            self.comply_axis = None
        return engaged

    def approach_speed_limit(self) -> float:
        """TCP speed cap (m/s) of the approach guard right now; inf when off, while holding the bar, or once the
        gripper is closed (the pull must not be slowed when the camera estimate leaves compliance off)."""
        if (not self.guard_enabled or self.comply_axis is not None or not np.isfinite(self.bar_dist)
                or self.grip_reading <= self.compliance_max_open):
            return np.inf
        d = max(0.0, self.bar_dist - self.guard_d_contact)
        return math.sqrt(self.guard_v_contact ** 2 + 2.0 * self.guard_a_brake * d)

    def bar_distance(self, tcp_b: np.ndarray, handle_b: np.ndarray, axis_b: np.ndarray) -> float:
        """Distance (m) from the TCP to the graspable handle bar: a segment through the handle centre, horizontal and
        across the drawer axis, half-length ``bar_half_length_m`` (0 = distance to the handle centre)."""
        rel = np.asarray(tcp_b, float) - np.asarray(handle_b, float)
        if self.compliance_bar_half <= 0.0:
            return float(np.linalg.norm(rel))
        bar = np.cross([0.0, 0.0, 1.0], np.asarray(axis_b, float))
        n = float(np.linalg.norm(bar))
        if n < 1e-9:                                       # vertical axis: no bar direction, use the centre
            return float(np.linalg.norm(rel))
        bar /= n
        along = float(np.clip(rel @ bar, -self.compliance_bar_half, self.compliance_bar_half))
        return float(np.linalg.norm(rel - along * bar))

    def reflex_relax(self, data, a: np.ndarray, axis_b: np.ndarray) -> np.ndarray:
        """Stop pushing (torque reflex): pull the target back onto the hand, keeping only the PULL along the drawer
        opening axis (``axis_b``, robot base frame), and keep only the action's pull along that axis.  The deploy
        loop's RELAX verdict and the training env (``control.torque_reflex``) both call this.

        Pushing INTO the drawer is dropped too: after the grasp-compliance fix, 2/3 of the remaining saturated steps
        were fingertips pressed into the drawer front or the handle (2026-11-18), which keeping both senses of the
        axis motion did not stop."""
        axis_b = np.asarray(axis_b, float)
        axis_b = axis_b / max(float(np.linalg.norm(axis_b)), 1e-9)
        self.relax(data, keep_axis=self.base_R @ axis_b)
        a = np.array(a, dtype=float, copy=True)
        axis_t = self.to_task(axis_b)                       # the action is in the task frame
        a[:3] = axis_t * max(0.0, float(a[:3] @ axis_t))
        return a

    def reset(self, data, grip_ctrl: float | None = None) -> None:
        self.tcp_target = self.tcp.pos(data).copy()
        self.R_target = self.R_nominal.copy()
        self.tcp_yaw = 0.0
        self.q_target = data.qpos[self.arm_qadr].copy()
        self.q_cmd = self.q_target.copy()
        self.v_cmd = np.zeros(len(self.arm_qadr))
        self._unwind = np.zeros(len(self.arm_qadr))
        self.comply_axis = None
        self.bar_dist = np.inf
        self.grip_reading = 1.0
        self.depth_limit = None                              # push guard: set again every step while enabled
        if grip_ctrl is not None:
            self.grip_cmd = float(grip_ctrl)

    def yaw_rotation(self, yaw: float) -> np.ndarray:
        """World-frame rotation by ``yaw`` (rad) about the robot base z axis."""
        c, s = math.cos(yaw), math.sin(yaw)
        return self.base_R @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ self.base_R.T

    def set_depth_limit(self, point_b, open_axis_b, min_depth: float | None, brake_a: float = 0.03) -> None:
        """Deploy push guard: keep the TCP target at least ``min_depth`` in front of ``point_b`` (robot base frame)
        along ``open_axis_b`` (the drawer's opening direction, base frame).  ``min_depth=None`` removes the limit."""
        if min_depth is None or point_b is None or not np.all(np.isfinite(point_b)):
            self.depth_limit = None
            return
        ax = self.base_R @ np.asarray(open_axis_b, float)
        ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
        self.depth_limit = (self.base_pos + self.base_R @ np.asarray(point_b, float), ax, float(min_depth))
        self.depth_brake_a = float(brake_a)              # m/s^2: braking into the drawer toward the limit

    def _depth_floor(self, cur: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """The push guard's limit as (point, opening axis, floor) in the world frame: how far in front of the bar
        point the TCP target, the feedforward step and the braking may take the hand.

        Normally the floor is the stop depth (``depth_limit``).  While grasp compliance is on (gripper closed near the
        bar) it is the stop depth or the hand's current depth, whichever is deeper: the hand never goes deeper than
        the stop, or than it already is if it is past the stop, but it isn't pulled back out to the stop either.
        Holding the bar, the hand sits past the stop, and pulling the target out to the stop dragged the drawer open
        during the hold (v11 base: final opening p90 25 cm).  With no limit at all under compliance (audit 2026-11-29
        fix 1.1), fingers that closed on air short of the bar could be driven into the drawer face (review
        2026-11-29)."""
        p_lim, ax_lim, d_min = self.depth_limit
        if self.comply_axis is None:
            return p_lim, ax_lim, d_min
        return p_lim, ax_lim, min(d_min, float((cur - p_lim) @ ax_lim))

    def push_guard(self, a: np.ndarray, tcp_b, handle_b, axis_b, g: dict) -> tuple[np.ndarray, bool]:
        """Push guard: don't push the hand into the drawer past the handle bar.  Shared by the deploy loop
        (drawer_deploy/runner.py, deploy.yaml ``push_guard``) and, from v11, the training env (task.yaml
        ``control.push_guard``), so simulation and the real arm stop the same way.

        Lab 2026-11-19: the real hand went ~1 cm deeper than in simulation and pushed a drawer that was 1.2 cm ajar
        shut.  2026-11-25: trimming the action alone let the lead / servo target carry the hand up to 2 cm past the
        stop and press a closed drawer at full torque (e-stop), so the TARGET depth is clamped too (with braking,
        ``set_depth_limit``).  Near the bar, the action's component INTO the drawer fades to zero as the TCP reaches
        ``stop_depth_m`` in front of the bar's centre line; pulling and sideways motion are untouched.  ``tcp_b``,
        ``handle_b``, ``axis_b``: robot base frame, the handle and axis as the camera reports them.
        Returns (action, engaged)."""
        if not np.all(np.isfinite(handle_b)) or not np.all(np.isfinite(axis_b)):
            return a, False                                  # invalid estimate: keep the last limit
        ax = np.asarray(axis_b, float) / max(float(np.linalg.norm(axis_b)), 1e-9)   # opening direction
        self.set_depth_limit(handle_b, ax, g.get("target_min_depth_m", g["stop_depth_m"]), float(g.get("brake_a", 0.03)))
        depth = float((np.asarray(tcp_b, float) - np.asarray(handle_b, float)) @ ax)   # > 0: hand in front of the bar
        if self.bar_distance(tcp_b, handle_b, ax) > g["near_m"] and depth > g["near_m"]:
            return a, False
        ax_t = self.to_task(ax)                              # the action is in the task frame (v9)
        into = float(np.asarray(a[:3], float) @ ax_t)
        if into >= 0:                                        # pulling / not moving in: fine
            return a, False
        keep = float(np.clip((depth - g["stop_depth_m"]) / g["ramp_m"], 0.0, 1.0))
        if keep >= 1.0:
            return a, False
        a = np.array(a, dtype=np.float32, copy=True)
        a[:3] = a[:3] - (1.0 - keep) * into * ax_t
        return a, True

    def lead(self, data) -> np.ndarray:
        """How far the TCP target is ahead of the measured TCP (robot base frame, m).
        A persistent lead while the hand is blocked means the arm is PUSHING."""
        return self.base_R.T @ (self.tcp_target - self.tcp.pos(data))

    def measured_yaw(self, data) -> float:
        """Yaw of the measured TCP relative to the nominal orientation (rad)."""
        R_rel = self.base_R.T @ self.tcp.mat(data) @ self.R_nominal.T @ self.base_R
        return float(math.atan2(R_rel[1, 0], R_rel[0, 0]))

    def relax(self, data, keep_axis: np.ndarray | None = None) -> None:
        """Safety reflex: pull the target back onto the measured hand so the arm stops pushing.
        ``keep_axis`` (world unit vector) keeps the lead along that direction (e.g. the drawer axis;
        with velocity actuation only the pulling sense of the servo push is kept)."""
        cur = self.tcp.pos(data)
        lead = self.tcp_target - cur
        keep = np.zeros(3) if keep_axis is None else keep_axis * float(lead @ keep_axis)
        self.tcp_target = cur + keep
        if self.rot_mode == "yaw":
            self.tcp_yaw = float(np.clip(self.measured_yaw(data), -self.max_yaw, self.max_yaw))
            self.R_target = self.yaw_rotation(self.tcp_yaw) @ self.R_nominal
        if self.actuation == "velocity":
            # The arm's own integrated target (Kortex internally, or the sim servo target) also pushes.  It can
            # only be pulled back through the SPEED command, so the next step adds the speed that unwinds it
            # (acceleration-limited like every command), keeping only the part along keep_axis.
            q = data.qpos[self.arm_qadr]
            if keep_axis is None:
                want = q.copy()
            else:
                J = self.tcp.jacobian(self.m, data, self.arm_dadr)
                d_tcp = J[:3] @ (self.q_cmd - q)
                # keep the PULL only: a push into the drawer (fingertips on the front) is released too
                e = np.concatenate([keep_axis * max(0.0, float(d_tcp @ keep_axis)), np.zeros(3)])
                want = q + dls_step(J, e, self.cc["ik_damping"])
            u = want - self.q_cmd
            if self.relax_deadband > 0.0:
                # deploy (2026-11-25): ignore the arm's normal droop under gravity / load.  Unwinding it every tick
                # (grasp compliance relaxes each period) re-centred the real arm's target on its sagging joints and it
                # crept ~3-7 deg/s at the wrist while holding the handle (the sim servos do not droop: 0 in training)
                u = np.sign(u) * np.maximum(np.abs(u) - self.relax_deadband, 0.0)
            self._unwind = u

    # ------------------------------------------------------------------- step
    def _limit_speed(self, dq: np.ndarray) -> np.ndarray:
        """Per-joint limit, like the real actuators.  (Scaling all joints together was tried first:
        near the wrist singularity the wrist joints ask for several rad/s and that throttled the
        whole arm to 0.05 m/s.)"""
        if self.joint_max_speed is None:
            return dq
        lim = self.joint_max_speed * self.servo_tau
        return np.clip(dq, -lim, lim)

    def joint_speed_command(self, dq: np.ndarray | None = None) -> np.ndarray:
        """Joint speeds (rad/s) to send to a real velocity-controlled arm this step.

        ``velocity`` actuation: the speed the controller computed (``dq`` is ignored); speed- and
        acceleration-limited exactly like in training.  ``position`` actuation (v1-v7 policies):
        ``dq / servo_tau``, which mimics the sim servo but OSCILLATED on the real arm (lab 2026-11-17)."""
        if self.actuation == "velocity":
            return self.v_cmd.copy()
        v = np.asarray(dq, float) / self.servo_tau
        return v if self.joint_max_speed is None else np.clip(v, -self.joint_max_speed, self.joint_max_speed)

    def limit_servo_target(self, q_cmd: np.ndarray, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Velocity actuation: where the integrated servo target may be, given the measured joints ``q`` and the
        commanded joint speed ``v``.  Shared by the training env, the deploy sim backend and the lab-log replay."""
        if self.servo_lead_margin is not None:
            centre = q + self.servo_tau * v                # the lead a joint moving at speed v naturally has
            q_cmd = np.clip(q_cmd, centre - self.servo_lead_margin, centre + self.servo_lead_margin)
        q_cmd = np.clip(q_cmd, q - self.servo_max_lag, q + self.servo_max_lag)
        if self.jguard_enabled:
            # v9d fix (docs/v9d_next_steps.md): the target may lead the joint by up to servo_max_lag (5.7 deg), which
            # carried the elbow past the guard's stop zone into the 5 deg abort after long pulls.  Keep the target out
            # of the stop zone (never beyond where the joint already is); the real arm has no such leading target.
            lo_s, hi_s = self.q_limits[:, 0] + self.jguard_stop, self.q_limits[:, 1] - self.jguard_stop
            q_cmd = np.where(q_cmd > hi_s, np.maximum(hi_s, np.minimum(q_cmd, q)), q_cmd)
            q_cmd = np.where(q_cmd < lo_s, np.minimum(lo_s, np.maximum(q_cmd, q)), q_cmd)
        return np.clip(q_cmd, self.q_limits[:, 0], self.q_limits[:, 1])  # never wind up past a joint limit

    def _velocity_command(self, v: np.ndarray) -> np.ndarray:
        """Speed + acceleration limits, like Kortex applies to joint-speed commands.

        The acceleration limit scales the whole speed CHANGE by one factor, so the hand keeps moving
        in the commanded direction.  (Clipping each joint separately bent the TCP path sideways
        whenever joints 2-3, whose limits are 10-20x lower than the wrist's, saturated.)"""
        if self.joint_max_speed is not None:
            v = np.clip(v, -self.joint_max_speed, self.joint_max_speed)
        if self.joint_max_accel is not None:
            dv = v - self.v_cmd
            room = self.joint_max_accel * self.dt
            over = np.max(np.abs(dv) / room)
            if over > 1.0:
                v = self.v_cmd + dv / over
        return v

    def _joint_brake_limit(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Max speed toward lower/upper limits from which each joint can brake to 0 before jguard_stop."""
        lo, hi = self.q_limits[:, 0], self.q_limits[:, 1]
        m_lo = np.maximum(0.0, q - lo - self.jguard_stop)
        m_hi = np.maximum(0.0, hi - q - self.jguard_stop)
        a_eff = 0.85 * self.joint_max_accel                   # 15 % margin for one tick of lag / servo tracking
        return np.sqrt(2.0 * a_eff * m_lo), np.sqrt(2.0 * a_eff * m_hi)

    def joint_guard(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Scale down joint speeds (or steps) that move a joint toward a limit closer than start_deg (see __init__),
        and cap speed toward a limit to the acceleration braking envelope so the real arm can stop before stop_deg.
        Records the removed amount (per second) in ``guard_correction``."""
        if not self.jguard_enabled:
            return v
        lo, hi = self.q_limits[:, 0], self.q_limits[:, 1]
        span = max(self.jguard_start - self.jguard_stop, 1e-6)
        f_lo = np.clip((q - lo - self.jguard_stop) / span, 0.0, 1.0)      # 1 = free, 0 = no motion toward the limit
        f_hi = np.clip((hi - q - self.jguard_stop) / span, 0.0, 1.0)
        out = np.where(v < 0, v * f_lo, v * f_hi)
        if self.joint_max_accel is not None:
            v_lo, v_hi = self._joint_brake_limit(q)
            out = np.where(out < 0, np.maximum(out, -v_lo), np.minimum(out, v_hi))
        self.guard_correction += float(np.linalg.norm(v - out))
        return out

    def step(self, a: np.ndarray, data) -> tuple[np.ndarray, float]:
        """Returns (joint position target for this control period, gripper command in ctrl units)."""
        cc = self.cc
        q = data.qpos[self.arm_qadr]
        self.guard_correction = 0.0
        lo, hi = self.q_limits[:, 0], self.q_limits[:, 1]
        if self.mode == "ee_delta":
            dpos = self.R_task @ (a[:3] * cc["ee_max_step"])      # the action is in the task frame
            if self.comply_axis is not None:                 # grasp compliance: soft across the drawer axis
                self.relax(data, keep_axis=self.comply_axis)
                dpos = self.comply_axis * float(dpos @ self.comply_axis)
                a = np.array(a, dtype=float, copy=True)
                if self.rot_mode == "yaw":
                    a[3] = 0.0                               # the handle sets the gripper yaw while held
            cur = self.tcp.pos(data)
            tcp_target_old, R_target_old = self.tcp_target.copy(), self.R_target.copy()
            # accumulate the target, but never let it run away from the real TCP (anti wind-up).
            # A large lead made the arm keep moving after the policy said "stop" and tore the
            # handle out of the gripper (see docs/training_issues.md).
            # commanded motion this step after the workspace box (the velocity feedforward); the lead clip
            # below only limits how far the target may run ahead, not how fast the policy asks to move
            ff_step = self.clip_to_workspace(self.tcp_target + dpos) - self.tcp_target
            # the lead box is clipped in the task frame too, so the controller is exactly symmetric about joint 1
            lead_t = np.clip(self.R_task.T @ (self.tcp_target + dpos - cur), -self.max_lead, self.max_lead)
            self.tcp_target = self.clip_to_workspace(cur + self.R_task @ lead_t)
            if self.depth_limit is not None:                 # push guard: never target past the stop
                p_lim, ax_lim, d_floor = self._depth_floor(cur)
                if self.comply_axis is None and float((cur - p_lim) @ ax_lim) < d_floor:
                    # the hand itself is past the stop: the arm's integrated servo target is pushing it (it ran
                    # ahead while the hand moved in).  Unwind it like the torque reflex does (relax), then hold the
                    # target at the stop so the feedback backs the hand out (sim 2026-11-25: target clamp alone
                    # still let the hand sit 2 cm past the stop at full torque for ~1 s).
                    # Keep tcp_target_old from BEFORE the relax: it sits at the stop, so this step's feedback backs the
                    # hand out.  Refreshing it after the relax (audit 2026-11-29 fix, reverted) zeroed that feedback
                    # on every step past the stop: the hand sat ~1.6 mm deeper and the closing fingertips hit the
                    # drawer front (> 5 N in 19.4 % vs 12.2 % of 500 drawers; docs/AUDIT_2026-11-29_FIXES.md section 6).
                    self.relax(data)
                dep = float((self.tcp_target - p_lim) @ ax_lim)
                if dep < d_floor:
                    self.tcp_target = self.tcp_target + (d_floor - dep) * ax_lim
                into = float(ff_step @ ax_lim)
                if into < 0 and float((cur + ff_step - p_lim) @ ax_lim) < d_floor:
                    ff_step = ff_step - into * ax_lim
            if self.rot_mode == "full":
                self.R_target = rotvec_to_mat(self.base_R @ (a[3:6] * cc["ee_max_rot_step"])) @ self.R_target
            elif self.rot_mode == "yaw":
                # yaw about the base z axis, limited to +/- ee_max_yaw_deg from the nominal orientation
                self.tcp_yaw = float(np.clip(self.tcp_yaw + a[3] * cc["ee_max_rot_step"], -self.max_yaw, self.max_yaw))
                self.R_target = self.yaw_rotation(self.tcp_yaw) @ self.R_nominal
            if self.actuation == "velocity":
                # feedforward = the motion the policy commanded this step; feedback = kp x lead before it
                lin = ff_step / self.dt + self.velocity_kp * (tcp_target_old - cur)
                ang = rotation_error(R_target_old, self.R_target) / self.dt + \
                    self.velocity_kp * rotation_error(self.tcp.mat(data), R_target_old)
                e = np.concatenate([lin, cc["ik_rot_weight"] * ang])
                J = self.tcp.jacobian(self.m, data, self.arm_dadr)
                v = dls_step(J, e, cc["ik_damping"])
                if self.cap_tcp_speed:                           # whole-vector scaling keeps the direction
                    sp = float(np.linalg.norm(J[:3] @ v))
                    if sp > self.max_tcp_speed:
                        v = v * (self.max_tcp_speed / sp)
                v_guard = self.approach_speed_limit()            # brake before a fingertip can touch the drawer
                if np.isfinite(v_guard):                         # (before the unwind: relaxing is never slowed)
                    sp = float(np.linalg.norm(J[:3] @ v))
                    if sp > v_guard:
                        v = v * (v_guard / sp)
                if self.depth_limit is not None and (self.comply_axis is None or self.depth_brake_comply):
                    # deploy push guard: brake so the hand can STOP at the limit.  The joint acceleration limits
                    # need ~2 cm to stop from the approach speed (sim 2026-11-25: the hand overshot a 5 mm stop by
                    # 2 cm), so the speed INTO the drawer is capped at sqrt(2 a gap) like the approach guard, but
                    # toward the stop point instead of the bar (whose distance grows again once the hand is past it)
                    p_lim, ax_lim, d_floor = self._depth_floor(cur)
                    gap = float((cur - p_lim) @ ax_lim) - d_floor
                    into = -float((J[:3] @ v) @ ax_lim)
                    allow = math.sqrt(2.0 * self.depth_brake_a * max(0.0, gap))
                    if into > allow:
                        corr = np.concatenate([(into - allow) * ax_lim, np.zeros(3)])
                        v = v + dls_step(J, corr, cc["ik_damping"])
                v = v + self._unwind / self.dt                   # pull a pushing servo target back (relax)
                self._unwind = np.zeros(len(q))
                v_prev = self.v_cmd.copy()
                v = self.joint_guard(q, v)                       # v9d: never drive a joint into its limit
                self.v_cmd = self._velocity_command(v)
                if self.jguard_enabled and self.joint_max_accel is not None:
                    # Whole-vector accel scaling above can throttle one joint's braking when another joint asks for a
                    # large dv; enforce per-joint braking toward the envelope at up to full joint_max_accel.
                    v_lo, v_hi = self._joint_brake_limit(q)
                    room = self.joint_max_accel * self.dt
                    self.v_cmd = np.where(self.v_cmd > v_hi, np.minimum(self.v_cmd, np.maximum(v_hi, v_prev - room)), self.v_cmd)
                    self.v_cmd = np.where(self.v_cmd < -v_lo, np.maximum(self.v_cmd, np.minimum(-v_lo, v_prev + room)), self.v_cmd)
                if self.cap_tcp_speed:                           # again on the FINAL command: the acceleration
                    sp = float(np.linalg.norm(J[:3] @ self.v_cmd))   # limit blends in the previous command
                    if sp > self.max_tcp_speed:
                        self.v_cmd = self.v_cmd * (self.max_tcp_speed / sp)
                # the sim servo target integrates the speed (Kortex does the same internally); it may
                # lead the measured joints by at most servo_max_lag (a blocked arm saturates its torque)
                self.q_cmd = self.limit_servo_target(self.q_cmd + self.v_cmd * self.dt, q, self.v_cmd)
                self.q_target = self.q_cmd.copy()
            else:
                e = np.concatenate([self.tcp_target - cur,
                                    cc["ik_rot_weight"] * rotation_error(self.tcp.mat(data), self.R_target)])
                dq = dls_step(self.tcp.jacobian(self.m, data, self.arm_dadr), e, cc["ik_damping"])
                dq = self._limit_speed(dq)
                if self.jguard_enabled:
                    dq = self.joint_guard(q, dq / self.dt) * self.dt
                self.q_target = np.clip(q + dq, lo, hi)
        else:
            self.q_target = np.clip(self.q_target + a[:len(q)] * cc["joint_max_step"], lo, hi)

        ga = float(a[-1])
        if cc["gripper_mode"] == "binary":
            ga = 1.0 if ga > 0 else -1.0
        target = self.grip_closed + (ga + 1) / 2 * (self.grip_open - self.grip_closed)
        # rate-limit like the real gripper (an instant close made the driven finger hit the bar
        # first and knock the hand off it -- see docs/training_issues.md)
        speed = cc.get("gripper_max_speed", np.inf)        # fraction of the full stroke per second
        if np.isfinite(speed):
            dmax = speed * abs(self.grip_open - self.grip_closed) * self.dt
            target = float(np.clip(target, self.grip_cmd - dmax, self.grip_cmd + dmax))
        self.grip_cmd = target
        return self.q_target, self.grip_cmd

    def gripper_open_fraction(self) -> float:
        """Current gripper command as 0 (closed) .. 1 (open) -- what the real gripper is sent."""
        return float((self.grip_cmd - self.grip_closed) / (self.grip_open - self.grip_closed))
