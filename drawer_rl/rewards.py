"""Reward function for drawer opening.

Kept separate from the environment so it can be edited / swapped without
touching simulation code.  Every term is returned individually (logged to
TensorBoard) and weighted by ``task.yaml -> reward.weights``.

Loopholes found in earlier runs and how this version closes them
(full write-up: docs/training_issues.md):
  * hooking the drawer-front edge instead of the handle -> opening terms are
    only paid while the handle is GRASPED, and finger contact with anything
    but the handle is penalised
  * "grasp" with a wide-open gripper                    -> grasp also requires
    the gripper to be closed past ``grasp_max_gripper_open``
  * yanking the drawer to its end stop                  -> progress reward is
    capped at the success opening; drawer speed above a limit is penalised
  * pushing the drawer shut costs nothing when gated    -> closing is ALWAYS
    penalised (only the positive part of progress is gated)
"""
from __future__ import annotations

import numpy as np


class DrawerReward:
    # term name -> sign (+1 reward, -1 penalty)
    TERMS = {
        "reach": +1, "align": +1, "grasp": +1, "open": +1, "open_progress": +1, "success": +1,
        "off_axis": -1, "collision": -1, "finger_contact": -1, "drawer_speed": -1,
        "handle_side_force": -1, "torque_saturation": -1, "joint_limit": -1,
        "action": -1, "action_rate": -1, "joint_vel": -1,
        # optional shaping for the slow (2.1 s) real gripper, weight 0 = off (docs/v8_training_diagnosis.md #3)
        "enclose": +1, "close_on_bar": +1,
        # v9d: potential-based shaping for closing the gripper on the bar (gamma*phi' - phi, phi = enclosed x closure),
        # and the joint guard's correction (rad/s of joint speed the controller removed near a limit)
        "grasp_progress": +1, "joint_guard": -1,
        # v10: how HARD the robot presses on the cabinet, drawer front or table (per impact_scale_N above impact_free_N)
        "impact": -1,
        # v10-nobase: the robot touching the drawer FRONT (face), per face_scale_N above face_free_N.  Applied OUTSIDE
        # penalty_total_cap (and not reduced while closing): inside the cap a 100 N fingertip hit cost < 1 % of an
        # episode's return, while rushing in a little sooner earned far more, so both policies drove the fingertips
        # into the face.  The face is avoidable (a grasp 4-12 mm in front of the bar centre never touches it and opens
        # as often), so this cannot become the sac_v9b "stop touching the handle" trap.
        "face_contact": -1,
    }

    def __init__(self, reward_cfg: dict, success_opening: float):
        self.w = {k: float(reward_cfg["weights"].get(k, 0.0)) for k in self.TERMS}
        unknown = set(reward_cfg["weights"]) - set(self.TERMS)
        if unknown:
            raise KeyError(f"Unknown reward terms in config: {unknown}")
        self.reach_scale = reward_cfg["reach_scale"]
        self.open_requires_grasp = reward_cfg.get("open_requires_grasp", True)
        self.max_drawer_speed = reward_cfg.get("max_drawer_speed", np.inf)
        self.align_power = reward_cfg.get("align_power", 1.0)
        self.side_force_free = reward_cfg.get("handle_side_force_free_N", 5.0)
        self.side_force_scale = reward_cfg.get("handle_side_force_scale_N", 10.0)
        self.torque_free = reward_cfg.get("torque_free_fraction", 0.85)
        self.impact_free = float(reward_cfg.get("impact_free_N", 20.0))
        self.impact_scale = float(reward_cfg.get("impact_scale_N", 20.0))
        self.face_free = float(reward_cfg.get("face_free_N", 2.0))
        self.face_scale = float(reward_cfg.get("face_scale_N", 10.0))
        fc = reward_cfg.get("face_cap")                 # per-step bound c*tanh(x/c) of the face term (None: unbounded)
        self.face_cap = None if fc in (None, 0) else float(fc)
        self.joint_margin_free = np.radians(reward_cfg.get("joint_limit_free_deg", 10.0))
        # v8 phase 2 (docs/v8_training_diagnosis.md): bound the two contact penalties per step with c*tanh(x/c).
        # Unbounded, a forceful opening scored BELOW hovering, so fine-tuning unlearned the task; bounded, pushing
        # less still always pays.  None = unbounded (v1-v8 phase 1).
        cap = reward_cfg.get("penalty_soft_cap")
        self.soft_cap = None if cap in (None, 0) else float(cap)
        # v9b: the WEIGHTED sum of all penalties per step, bounded the same way (C*tanh(P/C)).  With the terms only
        # capped one by one a step could cost ~14 while reaching earns <= 1.5, so on a hard placement every further
        # step lost reward and ending the episode early (joint-limit abort) became the best policy: runs/sac_v9
        # collapsed into 20-step episodes.  Bounded, the rest of an episode can cost at most C / (1 - gamma), and
        # ``abort_penalty`` (task.episode, paid once on an abort) is set above that.
        tcap = reward_cfg.get("penalty_total_cap")
        self.total_cap = None if tcap in (None, 0) else float(tcap)
        self.success_opening = success_opening
        # v9d: while the bar is between the fingers and the gripper is closing on it (not yet a grasp), the contact
        # penalties below are scaled by this.  The fingers have to touch / press the bar to close on it; at full weight
        # those ~40 steps paid ~0 per step (docs/v9c_research.md 2.4).  1 = off.
        self.closing_scale = float(reward_cfg.get("closing_penalty_scale", 1.0))
        self.shaping_gamma = float(reward_cfg.get("shaping_gamma", 0.99))
        self._phi = 0.0

    @staticmethod
    def _closure_phi(s: dict) -> float:
        return float(s.get("bar_enclosed", False)) * \
            float(np.clip(1.0 - s.get("gripper_pos_true", s.get("gripper_pos", 1.0)), 0.0, 1.0))

    def reset(self, s: dict) -> None:
        """Start of an episode: the shaping potential of the first state."""
        self._phi = self._closure_phi(s)

    def set_weights(self, weights: dict) -> None:
        """Change term weights during training (phase-2 penalty ramp)."""
        for k, v in weights.items():
            if k not in self.TERMS:
                raise KeyError(f"unknown reward term {k}")
            self.w[k] = float(v)

    def __call__(self, s: dict) -> tuple[float, dict]:
        """``s`` is the state dict produced by ``DrawerEnv._task_state``."""
        target = self.success_opening
        grasp = float(s["grasped"])
        gate = grasp if self.open_requires_grasp else 1.0

        # progress towards the target only (no reward for pulling past it)
        progress = (min(s["opening"], target) - min(s["prev_opening"], target)) / target
        progress = gate * progress if progress > 0 else progress     # closing is always penalised

        perp_vel = s["tcp_vel"] - s["open_axis"] * s["tcp_vel"].dot(s["open_axis"])
        drawer_speed = abs(s["opening"] - s["prev_opening"]) / s["dt"]
        terms = {
            "reach": 1.0 - np.tanh(self.reach_scale * s["tcp_to_handle_dist"]),
            # cos(angle)^p: p = 8 gives 0.97 at 5 deg, 0.76 at 15 deg -> a clear signal to turn the gripper
            "align": max(0.0, float(s["approach_axis"].dot(-s["open_axis"]))) ** self.align_power,
            "grasp": grasp,
            "open": gate * float(np.clip(s["opening"] / target, 0.0, 1.0)),
            "open_progress": progress,
            "success": gate * float(s["opening"] >= target),
            "off_axis": grasp * float(np.linalg.norm(perp_vel)),
            "collision": float(s["bad_contact"]),
            "finger_contact": float(s["finger_bad_contact"]),
            "drawer_speed": max(0.0, drawer_speed - self.max_drawer_speed),
            # load on the handle that is not a pull along the drawer axis (sideways, vertical, or pushing
            # the drawer shut): free in simulation (the slide joint is perfectly
            # rigid) but a real drawer jams or lifts and the real arm hits its torque limits
            "handle_side_force": max(0.0, float(np.hypot(s.get("handle_force_perp", 0.0),
                                                          min(s.get("handle_force_par", 0.0), 0.0)))
                                     - self.side_force_free) / self.side_force_scale,
            # joints driven close to their torque limit (the real Kinova faults there)
            "torque_saturation": float(np.sum(np.clip((np.asarray(s.get("torque_frac", 0.0)) - self.torque_free)
                                                      / (1.0 - self.torque_free), 0.0, None))),
            # closer than joint_limit_free_deg to a joint limit (> 1 = past the limit; MuJoCo limits are soft,
            # the audit found a policy pushing joints up to 7.8 deg past them)
            "joint_limit": max(0.0, (self.joint_margin_free - s.get("joint_margin", np.inf)) / self.joint_margin_free),
            "action": float(np.sum(s["action"] ** 2)),
            "action_rate": float(np.sum((s["action"] - s["prev_action"]) ** 2)),
            "joint_vel": float(np.sum(s["joint_vel"] ** 2)),
            # the handle bar sits between the finger pads, and how far the gripper has closed on it there
            "enclose": float(s.get("bar_enclosed", False)),
            "close_on_bar": float(s.get("bar_enclosed", False))
            * float(np.clip(1.0 - s.get("gripper_pos_true", s.get("gripper_pos", 1.0)), 0.0, 1.0)),
            "joint_guard": float(s.get("joint_guard", 0.0)),
            "impact": max(0.0, float(s.get("impact_force", 0.0)) - self.impact_free) / self.impact_scale,
            "face_contact": max(0.0, float(s.get("face_force", 0.0)) - self.face_free) / self.face_scale,
        }
        if self.face_cap:
            terms["face_contact"] = float(self.face_cap * np.tanh(terms["face_contact"] / self.face_cap))
        phi = self._closure_phi(s)
        terms["grasp_progress"] = self.shaping_gamma * phi - self._phi
        self._phi = phi
        if self.soft_cap:
            c = self.soft_cap
            for k in ("handle_side_force", "torque_saturation", "impact"):
                terms[k] = float(c * np.tanh(terms[k] / c))
        if self.closing_scale != 1.0 and s.get("bar_enclosed", False) and not s["grasped"]:
            for k in ("handle_side_force", "torque_saturation", "finger_contact"):
                terms[k] *= self.closing_scale
        pos = sum(self.w[k] * v for k, v in terms.items() if self.TERMS[k] > 0)
        neg = sum(self.w[k] * v for k, v in terms.items() if self.TERMS[k] < 0 and k != "face_contact")
        if self.total_cap:
            neg = self.total_cap * np.tanh(neg / self.total_cap)
        neg += self.w["face_contact"] * terms["face_contact"]      # v10-nobase: outside the total cap (see TERMS)
        return float(pos - neg), terms
