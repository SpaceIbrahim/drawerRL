"""v9d: the hand-written reach -> insert -> grasp -> pull controller the residual policy corrects.

It reads ONLY the policy's state dict -- what the deploy loop has on the real arm (Kortex feedback + the camera's
handle estimate, see drawer_rl.env.build_observation): tcp_pos, handle_pos, drawer_axis, drawer_opening (camera),
target_yaw, task_yaw (controller), in the robot base frame.  The training env feeds it the camera-model estimate
(noise, per-episode bias, delay, dropouts); the deploy PolicyAgent feeds it the live state dict.  Same code, same
inputs, so the residual policy learns corrections to exactly the controller that will run on the arm.

The logic is drawer_rl/scripted.py's (which opens ~80 % of the v9 placements from the camera-biased handle,
docs/v9c_research.md 2.5) with one addition: if the hand ends up more than ``regrasp_dist_m`` from the handle while
pulling (grip lost), it opens the gripper and starts over (``max_retries`` times).  It does not look at the gripper
reading: the real reading near the bar is offset per episode, which made the deploy ScriptedAgent's
"lost grasp" check misfire (18 % in the v9 env).

Actions use the controller's layout, in the TASK frame: [dx, dy, dz, (yaw rate), gripper] in [-1, 1].
"""
from __future__ import annotations

import math

import numpy as np

PHASES = ("approach", "insert", "grasp", "pull")


def _rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class ScriptedBase:
    DEFAULTS = {"standoff_m": 0.06, "approach_tol_m": 0.01, "approach_timeout": 80, "insert_tol_m": 0.006,
                "insert_timeout": 40, "grasp_extra_s": 0.25, "pull_speed": 0.10, "hold_extra_m": 0.02,
                "speed_gain": 3.0, "regrasp_dist_m": 0.05, "max_retries": 2,
                "grasp_hold": "handle",
                # 2026-11-23 shallow-grasp fix (docs/v9d_next_steps.md §7-8); the defaults keep v9d's behaviour:
                "grasp_depth_m": 0.0,        # insert to / hold this far BEHIND the measured bar centre while closing
                "grasp_until_still": False,  # pull only once the gripper reading has stopped changing ...
                "grasp_min_steps": 20,       # ... but not before this many steps of closing
                "grasp_still_steps": 10,     # ... "stopped" = the mean of the last N readings is within
                "grasp_still_tol": 0.03,     #     grasp_still_tol of the mean of the N before (the reading is noisy)
                "grasp_max_extra_steps": 30,  # ... and at most grasp_wait + this
                "keep_direction": False,     # v10: scale a saturated move command as a whole (not per axis)
                "approach_brake_m": 0.0,     # v10: approach command <= distance to the stand-off point / this (0: off)
                "approach_brake_min": 0.1,   #      ... but never below this (so it still arrives)
                "pull_brake_m": 0.0}         # v10: pull speed falls to 30 % over the last this-many m before the
                                             #      hold point (0: off; the lagging arm over-pulled 17 -> 24 cm)
    # (Tried for v10 and removed, docs/v10.md: never steering deeper than the bar's depth at the start of the insert,
    # and holding the hand once it stops getting deeper.  Both made the grasps shallower: more slips, re-grasps and,
    # through those, MORE hard contacts.)

    def __init__(self, task_cfg: dict, cfg: dict | None = None):
        c = dict(self.DEFAULTS)
        c.update(cfg or {})
        self.c = c
        cc = task_cfg["control"]
        self.dt = 1.0 / float(cc["frequency_hz"])
        self.step_m = float(cc["ee_max_step"])
        self.rot_step = float(cc.get("ee_max_rot_step", 0.05))
        self.has_yaw = cc.get("ee_rotation_actions") == "yaw"
        self.n_act = 3 + (1 if self.has_yaw else 0) + 1
        self.velocity = cc.get("actuation", "position") == "velocity"
        self.k = float(c["speed_gain"]) * self.dt if self.velocity else 1.0
        self._gms = cc.get("gripper_max_speed")
        self._speed_scale = 1.0
        # The insert aims at the bar centre (grasp_depth_m) even when the push guard stops the hand 1.5 cm short of
        # the estimated bar: the insert then runs its timeout pressed at the guard's stop, which is what puts the bar
        # deep enough in the fingers.  Aiming AT the stop point (audit 2026-11-29 fix, reverted) closed the gripper
        # ~5 mm shallower: 70.8 % vs 91.8 % of 500 held-out drawers (docs/AUDIT_2026-11-29_FIXES.md section 6).
        self.grasp_wait = self._compute_grasp_wait(1.0)
        self.target_opening = float(task_cfg["episode"]["success_opening"])
        self.reset()

    def _compute_grasp_wait(self, scale: float) -> int:
        if not self._gms:
            return max(25, int(math.ceil(25.0 / scale)))
        gms = float(self._gms) * scale
        return max(25, int(math.ceil((1.0 / gms + float(self.c["grasp_extra_s"])) / self.dt)))

    def set_speed_scale(self, scale: float) -> None:
        self._speed_scale = max(0.05, float(scale))
        self.grasp_wait = self._compute_grasp_wait(self._speed_scale)

    def reset(self) -> None:
        self.phase, self.t, self.t_phase, self.retries = "approach", 0, 0, 0
        self._grip_hist = []

    def _go(self, phase: str) -> None:
        self.phase, self.t_phase = phase, 0
        self._grip_hist = []

    def _gripper_settled(self, grip: float | None) -> bool:
        """Closing finished: the gripper reading has stopped changing (it stops on the bar, or closes fully on
        nothing).  The reading's offset differs per episode on the real arm, so only its CHANGE is used."""
        c = self.c
        if grip is None:
            return self.t_phase > self.grasp_wait
        self._grip_hist.append(float(grip))
        n = int(c["grasp_still_steps"])
        if self.t_phase > self.grasp_wait + int(c["grasp_max_extra_steps"]):
            return True
        if self.t_phase < int(c["grasp_min_steps"]) or len(self._grip_hist) < 2 * n:
            return False
        h = self._grip_hist
        return abs(float(np.mean(h[-n:])) - float(np.mean(h[-2 * n:-n]))) < float(c["grasp_still_tol"])

    def phase_onehot(self) -> np.ndarray:
        v = np.zeros(len(PHASES), np.float32)
        v[PHASES.index(self.phase)] = 1.0
        return v

    def act(self, s: dict) -> np.ndarray:
        """One control step: advances the phase and returns the base action (task frame, [-1, 1])."""
        c = self.c
        tcp = np.asarray(s["tcp_pos"], float)
        h = np.asarray(s["handle_pos"], float)
        ax = np.asarray(s["drawer_axis"], float)
        ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
        opening = float(s["drawer_opening"])
        task_yaw = float(s.get("task_yaw", 0.0) or 0.0)
        g = 1.0
        pull_vec = None
        if self.phase == "approach":                       # line up standoff_m in front of the handle
            goal = h + ax * c["standoff_m"]
            if np.linalg.norm(goal - tcp) < c["approach_tol_m"] or self.t_phase > c["approach_timeout"] / self._speed_scale:
                self._go("insert")
        elif self.phase == "insert":                       # straight in (grasp_depth_m behind the bar centre)
            goal = h - ax * c["grasp_depth_m"]
            if np.linalg.norm(goal - tcp) < c["insert_tol_m"] or self.t_phase > c["insert_timeout"] / self._speed_scale:
                self._go("grasp")
        elif self.phase == "grasp":                        # close and wait for the rate-limited gripper
            # "handle": keep steering onto the measured handle (scripted.py); "hand": hold still where the hand is
            goal, g = (h - ax * c["grasp_depth_m"] if c["grasp_hold"] == "handle" else tcp), -1.0
            done = (self._gripper_settled(s.get("gripper_pos")) if c["grasp_until_still"]
                    else self.t_phase > self.grasp_wait)
            if done:
                self._go("pull")
        else:                                              # pull along the drawer axis, then hold
            g = -1.0
            if (np.linalg.norm(h - tcp) > c["regrasp_dist_m"] and opening < self.target_opening
                    and self.retries < c["max_retries"]):
                self.retries += 1                          # the handle is no longer in the hand: start over
                self._go("approach")
                goal, g = h + ax * c["standoff_m"], 1.0
            elif opening < self.target_opening + c["hold_extra_m"]:
                goal = tcp
                pull_vec = ax
            else:
                goal = tcp
        if pull_vec is not None and c["pull_brake_m"] > 0:
            left = self.target_opening + c["hold_extra_m"] - opening
            pull_vec = pull_vec * float(np.clip(left / c["pull_brake_m"], 0.3, 1.0))
        to_task = _rot_z(task_yaw).T
        a = np.zeros(self.n_act, np.float32)
        if pull_vec is not None and self.velocity:         # steady pull (drawer speed limit 0.25 m/s)
            a[:3] = np.clip(to_task @ (pull_vec * c["pull_speed"] * self.dt / self.step_m), -1, 1)
        elif pull_vec is not None:
            a[:3] = np.clip(to_task @ (pull_vec * 0.02 / self.step_m), -1, 1)
        else:
            v = to_task @ (self.k * (goal - tcp) / self.step_m)
            # v10: clipping each axis on its own bends a long move diagonal (from Home the hand overshot the handle
            # 20 cm sideways); keep_direction scales the whole vector instead
            a[:3] = v / max(1.0, float(np.max(np.abs(v)))) if c["keep_direction"] else np.clip(v, -1, 1)
            if self.phase == "approach" and c["approach_brake_m"] > 0:
                # v10: the arm lags ~0.5 s behind the command, so a fast approach from Home coasted 6 cm past the
                # stand-off point into the bar: the allowed speed falls with the distance left
                cap = max(c["approach_brake_min"], float(np.linalg.norm(goal - tcp)) / c["approach_brake_m"])
                a[:3] *= min(1.0, cap / max(float(np.max(np.abs(a[:3]))), 1e-9))
        if self.has_yaw:                                   # turn the gripper to face the drawer
            want = math.atan2(-ax[1], -ax[0]) - task_yaw
            want = (want + math.pi) % (2 * math.pi) - math.pi
            a[3] = float(np.clip(self.k * (want - float(s["target_yaw"])) / self.rot_step, -1, 1))
        a[-1] = g
        self.t += 1
        self.t_phase += 1
        return a
