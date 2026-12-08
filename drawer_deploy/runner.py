"""The deploy loop: measured arm state + vision -> agent -> shared controller -> robot.

    read joints -> kinematic twin -> drawer state (vision) -> safety verdict
      -> action (policy / scripted fallback / probe) -> controller -> joint step -> robot

One ``DeployRunner.run()`` is one attempt.  It can be limited to a *stage* (approach only,
grasp only) for step-by-step testing on the real arm, slowed down with ``speed_scale``, and
it logs every control period for later comparison with the simulator.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import math

import numpy as np

from .agents import Agent
from .backends.base import RobotBackend
from .drawer_source import DrawerSource
from .safety import ABORT, HOLD, RELAX, SafetyMonitor, preflight
from .twin import Twin

STAGES = ("approach", "grasp", "full", "probe")


class DeployRunner:
    def __init__(self, backend: RobotBackend, twin: Twin, agent: Agent, source: DrawerSource | None,
                 deploy_cfg: dict, stage: str = "full", speed_scale: float | None = None,
                 placement_map=None, log_dir=None, verbose: bool = True, on_tick=None, skip_preflight=False):
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        self.backend, self.twin, self.agent, self.source = backend, twin, agent, source
        self.cfg, self.stage = deploy_cfg, stage
        self.speed_scale = float(np.clip(deploy_cfg["control"]["speed_scale"] if speed_scale is None else speed_scale,
                                         0.05, 1.0))
        self.safety = SafetyMonitor(deploy_cfg["safety"], twin, backend.torque_limits)
        self.placement_map = placement_map
        self.log_dir = None if log_dir is None else Path(log_dir)
        self.verbose, self.on_tick, self.skip_preflight = verbose, on_tick, skip_preflight
        tc = twin.cfg["task"]
        # finish.success_opening_m: declare success (then release and back off) at this opening instead of the policy's
        # training target (2026-12-01: the real pull overloaded joint 2 before 15 cm; it reached 8-9 cm)
        self.target_opening = float(deploy_cfg["finish"].get("success_opening_m") or tc["episode"]["success_opening"])
        self.step_m = tc["control"]["ee_max_step"]
        self.n_act = twin.controller.n_act
        self.has_yaw = twin.controller.rot_mode == "yaw"

    # ------------------------------------------------------------------ utils
    def _say(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _release_after_abort(self, fin: dict, result: dict) -> None:
        """Abort while gripping the handle: keep the arm still and open the gripper before the final stop.  2026-12-01:
        an abort mid-pull left the hand closed on the bar; the stopped arm, its shoulder already past its torque limit,
        sagged and dragged the drawer front down.  Zero joint speeds keep the arm where it is (and the watchdog quiet);
        Base.Stop() would also halt the gripper, so this waits for it to read open (finish.release_min_open), at most
        finish.release_max_s."""
        b = self.backend
        self._say("letting go of the handle (abort while gripping)")
        t0, z6 = None, np.zeros(6)
        try:
            while True:
                b.command(z6, 1.0, v=z6)
                b.tick()
                arm = b.read()
                t0 = arm.t if t0 is None else t0
                if arm.gripper_pos >= float(fin.get("release_min_open", 0.75)) or arm.t - t0 >= float(fin.get("release_max_s", 3.0)):
                    break
            result["released_on_abort"] = round(float(arm.gripper_pos), 2)
        except Exception as ex:  # noqa: BLE001 - the arm may be faulted: the final stop and the e-stop remain
            self._say(f"could not open the gripper after the abort: {ex}")
            result["released_on_abort"] = None

    def _zero(self, grip: float) -> np.ndarray:
        a = np.zeros(self.n_act, np.float32)
        a[-1] = grip
        return a

    def _drawer_fields(self, drawer, last: dict) -> dict:
        if (drawer is not None and drawer.valid
                and np.all(np.isfinite(drawer.handle_pos)) and np.all(np.isfinite(drawer.drawer_axis))):
            op = (float(drawer.drawer_opening)
                  if (drawer.opening_valid and np.isfinite(drawer.drawer_opening))
                  else last.get("drawer_opening", 0.0))
            last = {"handle_pos": np.asarray(drawer.handle_pos, float),
                    "drawer_axis": np.asarray(drawer.drawer_axis, float),
                    "drawer_opening": op}
        return last

    # -------------------------------------------------------------------- run
    def run(self) -> dict:
        b, twin, ctrl, c = self.backend, self.twin, self.twin.controller, self.cfg
        fin, st = c["finish"], c["stages"]
        log = {k: [] for k in ("t", "q", "dq", "torque", "gripper_pos", "action", "tcp_pos", "target_lead", "handle_pos",
                               "drawer_axis", "drawer_opening", "drawer_valid", "verdict", "mode", "torque_frac",
                               "tcp_speed", "agent_status", "drawer_age", "drawer_predicted", "guard_engaged",
                               "approach_cap", "pull_cap", "guard_reflex", "gripper_corr", "gripper_used")}
        result = {"outcome": "timeout", "reasons": [], "stage": self.stage, "agent": self.agent.name,
                  "speed_scale": self.speed_scale, "n_relax": 0, "n_hold": 0}
        # Slow the gripper down with the arm.  The policy starts closing in flight, timed for its trained speed; with
        # only the arm slowed (lab 2026-11-19, speed 0.3) the fingers were shut 6 cm before the bar.
        cc = ctrl.cc
        grip_speed0 = cc.get("gripper_max_speed")
        if grip_speed0 is not None and np.isfinite(grip_speed0):
            cc["gripper_max_speed"] = grip_speed0 * self.speed_scale
        if hasattr(self.agent, "set_speed_scale"):
            self.agent.set_speed_scale(self.speed_scale)
        grip_hist = []
        try:
            arm = b.read()
            if self.source is not None:
                self.source.start()
            drawer = self.source.get(arm.t) if self.source is not None else None
            needs_drawer = self.stage != "probe"
            # v9: the policy works in a frame turned toward the drawer's bearing, measured now by the camera exactly as
            # training computed it (drawer_deploy/placement.py).  It stays fixed for the attempt.
            if getattr(twin, "uses_task_frame", False):
                from .placement import task_yaw_from_drawer
                yaw = task_yaw_from_drawer(drawer, twin) if needs_drawer else None
                if yaw is None:
                    yaw = float(arm.q[0] - twin.q_start[0])      # probe / no drawer: the frame the arm is facing
                twin.set_task_yaw(yaw)
                result["task_yaw_deg"] = round(float(np.degrees(yaw)), 2)
            twin.reset(arm)
            self.agent.reset()
            self.safety.reset()
            if not self.skip_preflight:
                nom = twin.cfg["scene"]["drawer_placement"]
                y_range = twin.cfg["task"]["randomization"].get("drawer_offset_y")
                problems = preflight(c["preflight"], twin, arm, drawer if needs_drawer else _NoDrawer(),
                                     self.placement_map, nom["x"], nom["yaw_deg"], nom["y"], y_range) if needs_drawer else \
                    [p for p in preflight(c["preflight"], twin, arm, _NoDrawer()) if "start pose" in p]
                if problems:
                    result.update(outcome="preflight_failed", reasons=problems)
                    self._say("PRE-FLIGHT FAILED:\n  " + "\n  ".join(problems))
                    return result

            fields = self._drawer_fields(drawer, {"handle_pos": np.full(3, np.nan), "drawer_axis": np.array([-1.0, 0, 0]),
                                                  "drawer_opening": 0.0})
            mode, t_mode, t_start = "run", None, None
            self._relaxed_for = None
            if hasattr(ctrl, "relax_deadband"):          # real-arm droop deadband for relax (deploy.yaml control)
                ctrl.relax_deadband = math.radians(float(self.cfg["control"].get("relax_deadband_deg", 0.0)))
            last_grip, success_since, grasp_since, retreat_goal = 1.0, None, None, None
            min_release_open = float(fin.get("release_min_open", 0.75))
            # the gripper command is rate-limited by gripper_max_speed x speed_scale (above), so it opens slower too
            max_release_s = float(fin.get("release_max_s", 3.0)) / self.speed_scale
            max_retreat_s = 3.0 / self.speed_scale
            max_ticks = int(c["safety"]["max_duration_s"] / b.dt) + int((max_release_s + max_retreat_s + 2.0) / b.dt)
            for _ in range(max_ticks):
                arm = b.read()
                if t_start is None:
                    t_start = t_mode = arm.t               # measured from tick 0 (after camera startup & preflight)
                twin.sync(arm)
                if self.source is not None and hasattr(self.source, "set_arm_occluders"):
                    self.source.set_arm_occluders(arm.t, twin.occluder_boxes())   # mask the arm out of the image
                if self.source is not None and hasattr(self.source, "set_arm_pose"):
                    self.source.set_arm_pose(arm.t, twin.tcp_pos(), twin.tcp_rot())  # gripper-tag estimator
                if self.source is not None and hasattr(self.source, "observe_arm"):
                    self.source.observe_arm(arm, twin)          # camera-free source: opening from the held hand
                drawer = self.source.get(arm.t) if self.source is not None else None
                verdict = self.safety.assess(arm, drawer, drawer_needed=needs_drawer and mode == "run",
                                             check_timeout=mode == "run")
                if not getattr(self.safety, "last_handle_jump", False):
                    fields = self._drawer_fields(drawer, fields)
                state = {**twin.robot_state(arm), **fields}
                tcp, axis = state["tcp_pos"], fields["drawer_axis"]
                if verdict.level == ABORT:
                    b.stop()
                    if result.get("outcome") in ("success", "stage_done") and mode != "run":
                        # the task was already done; the stop came in the finishing routine (release / retreat), e.g.
                        # a joint that holds the open drawer ~5.5 deg from its limit crossing 5 deg while backing
                        # away.  The arm stops all the same, but the attempt stays a success (rehearsal 2026-11-18:
                        # 3 of 40 declared successes were reported as aborts this way).
                        result.update(finish_stopped=True, reasons=verdict.reasons)
                        self._say("STOPPED during the finish (task already done): " + "; ".join(verdict.reasons))
                    else:
                        result.update(outcome="aborted", reasons=verdict.reasons)
                        self._say("ABORT: " + "; ".join(verdict.reasons))
                    self._log(log, arm, self._zero(last_grip), state, drawer, verdict, mode)
                    # any stop while the gripper is not yet open -- mid-pull, or (2026-12-01 12:27) 70 ms into the
                    # release, before the gripper had moved: Base.Stop() halted the opening and the stopped arm, still
                    # gripping, sagged and dragged the drawer front down
                    if (fin.get("release_on_abort", True) and self.stage not in ("approach", "probe")
                            and arm.gripper_pos < float(fin.get("release_min_open", 0.75))):
                        self._release_after_abort(fin, result)
                    break

                closed = arm.gripper_pos < st["grasp_closed_below"]
                grip_hist.append((arm.t, arm.gripper_pos))
                settle = st.get("grasp_settle_s", 0.3)
                recent = [g for tt, g in grip_hist if arm.t - tt <= settle]
                # "holding the bar": closed but NOT shut on air, and no longer closing (lab 2026-11-19: a gripper that
                # had closed on nothing 3.6 cm short of the bar was taken for a grasp)
                holding = (closed and arm.gripper_pos >= st.get("grasp_min_open", 0.03)
                           and len(grip_hist) * b.dt >= settle and max(recent) - min(recent) < 0.02)
                dist = float(np.linalg.norm(fields["handle_pos"] - tcp)) if needs_drawer else np.inf
                # ---------------------------------------------------- decide the action
                # 2026-11-25: relax ONCE when a hold starts, then hold that pose.  Relaxing every tick re-centred the
                # target on the measured (sagging) joints each period, so the real arm crept with gravity and the handle
                # load (lab grasp stage: 7 mm down and 1 cm out in a 1.8 s hold, 2.5 cm more after the release).  The
                # sim servos do not sag, so the rehearsal never showed it.
                hold_key = ("safety_hold" if (mode == "run" and verdict.level == HOLD) else
                            "grasp_hold" if (mode == "run" and self.stage == "grasp" and grasp_since is not None) else
                            mode if mode in ("release", "done") else None)

                if hold_key is None:
                    self._relaxed_for = None                  # not holding: the next hold relaxes once again

                def relax_once(key=hold_key):
                    if key is not None and key != getattr(self, "_relaxed_for", None):
                        ctrl.relax(twin.d)
                    self._relaxed_for = key

                if mode == "run":
                    if verdict.level == HOLD:
                        a = self._zero(last_grip)
                        relax_once("safety_hold")
                        result["n_hold"] += 1
                    else:
                        a = np.asarray(self.agent.act(state), np.float32).copy()
                        a[:-1] *= self.speed_scale
                        if verdict.level == RELAX:
                            # stop pushing: keep only the motion along the drawer axis (the same torque reflex
                            # runs in training when control.torque_reflex is enabled)
                            a = ctrl.reflex_relax(twin.d, a, axis).astype(np.float32)
                            result["n_relax"] += 1
                        a = self._push_guard(a, tcp, fields, result)
                    if self.stage == "approach":
                        a[-1] = 1.0
                        if verdict.level != HOLD and dist < st["approach_stop_m"]:
                            result["outcome"] = "stage_done"
                            mode = "done"
                    elif self.stage == "grasp":
                        if verdict.level != HOLD and holding and dist < st.get("grasp_max_dist_m", 0.03):
                            grasp_since = arm.t if grasp_since is None else grasp_since
                            a = self._zero(-1.0)                      # hold the handle, do not pull
                            relax_once("grasp_hold")
                            if arm.t - grasp_since >= st["grasp_hold_s"]:
                                result["outcome"] = "stage_done"
                                mode, t_mode = "release", arm.t
                        elif verdict.level != HOLD and closed and dist < st.get("grasp_max_dist_m", 0.03):
                            # 2026-11-25: gripper closed on the bar but not settled yet ("holding" needs grasp_settle_s
                            # of a steady reading): the grasp stage must not pull, so freeze the hand and let only the
                            # gripper finish closing (the policy started its pull here: 2-5 mm of drawer in sim)
                            a = np.asarray(a, np.float32).copy()
                            a[:-1] = 0.0
                            a[-1] = -1.0
                    elif self.stage == "probe":
                        if getattr(self.agent, "done", False):
                            result["outcome"] = "probe_done"
                            mode = "done"
                    else:                                             # full task: watch for success
                        fresh_open = (verdict.level != HOLD and drawer is not None and drawer.valid
                                      and drawer.opening_valid)
                        if fresh_open and fields["drawer_opening"] >= self.target_opening and closed:
                            success_since = arm.t if success_since is None else success_since
                            if arm.t - success_since >= fin["success_hold_s"]:
                                result.update(outcome="success", time_to_open_s=round(success_since - t_start, 2))
                                self._say(f"SUCCESS: drawer {fields['drawer_opening'] * 100:.1f} cm open after "
                                          f"{success_since - t_start:.1f} s")
                                mode, t_mode = ("release", arm.t) if fin["on_success"] == "release_and_retreat" else ("done", arm.t)
                        elif verdict.level != HOLD:
                            success_since = None
                    if arm.t - t_start > c["safety"]["max_duration_s"] and mode == "run":
                        result["outcome"] = "timeout"
                        mode = "done"
                elif mode == "release":                               # open the gripper, stay limp
                    a = self._zero(1.0)
                    relax_once("release")
                    elapsed_rel = arm.t - t_mode
                    if (elapsed_rel >= fin["release_s"] and arm.gripper_pos >= min_release_open) or elapsed_rel >= max_release_s:
                        mode, t_mode = "retreat", arm.t
                        ax_u = np.asarray(axis, float)
                        ax_u = ax_u / max(float(np.linalg.norm(ax_u)), 1e-9)
                        retreat_goal = tcp + ax_u * fin["retreat_m"]
                elif mode == "retreat":                               # back away along the drawer axis
                    a = self._zero(1.0)
                    k = 3.0 * b.dt if ctrl.actuation == "velocity" else 1.0
                    a[:3] = np.clip(ctrl.to_task(k * (retreat_goal - tcp) / self.step_m), -0.5, 0.5) * self.speed_scale
                    if verdict.level == RELAX:
                        a = ctrl.reflex_relax(twin.d, a, axis).astype(np.float32)
                        result["n_relax"] += 1
                    if np.linalg.norm(retreat_goal - tcp) < 0.005 or arm.t - t_mode > max_retreat_s:
                        mode = "done"
                if mode == "done":
                    a = self._zero(last_grip if self.stage in ("approach", "probe") or fin["on_success"] == "hold"
                                   or result["outcome"] == "timeout" else 1.0)
                    ctrl.relax(twin.d)

                # ---------------------------------------------- controller -> robot
                a = np.clip(np.nan_to_num(a), -1.0, 1.0)
                last_grip = float(a[-1])
                not_active = (mode != "run" or verdict.level == HOLD
                              or self._relaxed_for in ("safety_hold", "grasp_hold", "release", "done"))
                if not_active and hasattr(ctrl, "set_depth_limit"):
                    # Never let a stale push-guard depth limit tug the arm or re-trigger relax() during a hold/finish.
                    ctrl.set_depth_limit(None, None, None)
                if hasattr(twin, "update_guards"):
                    # partner policy (drawer_deploy/partner.py): its controller's own per-period rules, as in its
                    # training env: compliance -> approach guard -> pull guard -> torque reflex
                    twin.update_guards(arm, fields if needs_drawer else {"handle_pos": np.full(3, np.nan),
                                                                         "drawer_axis": np.full(3, np.nan)},
                                       self._torque_frac(arm))
                elif ctrl.compliance_enabled and needs_drawer and not_active:
                    # No compliance while holding still (safety_hold / grasp_hold) or finishing (release / retreat).
                    ctrl.comply_axis = None
                elif ctrl.compliance_enabled and needs_drawer:     # same grasp-compliance rule as in training
                    ctrl.update_compliance(arm.gripper_pos, tcp, fields["handle_pos"], fields["drawer_axis"])
                q_target, _ = ctrl.step(a, twin.d)
                dq = q_target - arm.q
                b.command(dq, ctrl.gripper_open_fraction(), v=ctrl.joint_speed_command(dq))
                self._log(log, arm, a, state, drawer, verdict, mode)
                if self.on_tick is not None:
                    self.on_tick(self, arm, state, a, verdict, mode)
                b.tick()
                if mode == "done":
                    break
        except KeyboardInterrupt:
            result.update(outcome="aborted", reasons=["stopped by the operator (Ctrl+C)"])
            self._say("STOPPED by the operator")
        except Exception as ex:  # noqa: BLE001 - e-g. the arm faulted after an e-stop: keep (and save) the log
            result.update(outcome="error", reasons=[f"{type(ex).__name__}: {str(ex).splitlines()[0][:200] if str(ex) else ''}"])
            self._say(f"ERROR (arm stopped): {result['reasons'][0]}")
        finally:
            b.stop()
            if self.source is not None:
                self.source.stop()
                for k, fn in (("vision_latency", "latency_report"), ("vision_provenance", "provenance"),
                              ("vision_gripper", "gripper_report")):
                    if hasattr(self.source, fn):
                        try:
                            v = getattr(self.source, fn)()
                            if v is not None:              # (no gripper report from the default pipeline)
                                result[k] = v
                        except Exception as ex:  # noqa: BLE001 - never lose the log over a report
                            result[k] = {"error": str(ex)[:200]}
            if grip_speed0 is not None:
                cc["gripper_max_speed"] = grip_speed0
            if hasattr(self.agent, "set_speed_scale"):
                self.agent.set_speed_scale(1.0)
        result["duration_s"] = round(float(log["t"][-1] - log["t"][0]), 2) if log["t"] else 0.0
        result["max_torque_frac"] = round(float(np.max(log["torque_frac"])), 3) if log["torque_frac"] else 0.0
        result["final_opening"] = round(float(log["drawer_opening"][-1]), 4) if log["drawer_opening"] else None
        if self.log_dir is not None:
            result["log"] = str(self._save(log, result))
        return result

    def _torque_frac(self, arm) -> np.ndarray:
        """|joint torque| / limit per joint, as the safety monitor computes it (zeros when torque is not used)."""
        lim = self.safety.torque_limits
        if not self.cfg["safety"].get("use_torque", True) or arm.torque is None or lim is None:
            return np.zeros(len(arm.q))
        return np.abs(np.asarray(arm.torque, float)) / lim

    def _push_guard(self, a, tcp, fields, result):
        """Don't push the hand into the drawer past the handle bar.

        Lab 2026-11-19: the real hand went ~1 cm deeper than in simulation (to the bar's centre line) and pushed a drawer
        that was 1.2 cm ajar shut.  Near the bar, the action's component INTO the drawer is scaled down to zero as the
        TCP reaches ``push_guard.stop_depth_m`` in front of the bar's centre line; pulling and sideways motion are
        untouched.  Off unless deploy.yaml ``push_guard.enabled``."""
        g = self.cfg.get("push_guard", {})
        h, axis = fields["handle_pos"], fields["drawer_axis"]
        ctrl = self.twin.controller
        can_limit = hasattr(ctrl, "set_depth_limit")      # the partner's controller (drawer_partner) has no target clamp
        if not g.get("enabled") or not np.all(np.isfinite(h)) or not np.all(np.isfinite(axis)):
            if not g.get("enabled") and can_limit:
                ctrl.set_depth_limit(None, None, None)
            return a                                     # (invalid estimate: keep the last limit)
        if hasattr(ctrl, "push_guard"):                      # v11: the same code the training env runs
            a, engaged = ctrl.push_guard(a, tcp, h, axis, g)
            if engaged:
                result["n_push_guard"] = result.get("n_push_guard", 0) + 1
            return a
        ax = np.asarray(axis, float) / max(np.linalg.norm(axis), 1e-9)       # opening direction (toward the robot)
        # 2026-11-25: also clamp the controller's TARGET depth (trimming the action alone let the lead / servo target
        # carry the hand up to 2 cm past the stop and press a closed drawer at full torque; lab e-stop)
        if can_limit:
            ctrl.set_depth_limit(h, ax, g.get("target_min_depth_m", g["stop_depth_m"]), float(g.get("brake_a", 0.03)))
        rel = tcp - h
        depth = float(rel @ ax)                                             # > 0: hand in front of the bar
        if self.twin.controller.bar_distance(tcp, h, ax) > g["near_m"] and depth > g["near_m"]:
            return a
        ax_t = self.twin.controller.to_task(ax)                             # the action is in the task frame (v9)
        into = float(np.asarray(a[:3], float) @ ax_t)
        if into >= 0:                                                       # pulling / not moving in: fine
            return a
        keep = float(np.clip((depth - g["stop_depth_m"]) / g["ramp_m"], 0.0, 1.0))
        if keep < 1.0:
            a = a.copy()
            a[:3] = a[:3] - (1.0 - keep) * into * ax_t
            result["n_push_guard"] = result.get("n_push_guard", 0) + 1
        return a

    # ------------------------------------------------------------------- logs
    def _log(self, log, arm, a, state, drawer, verdict, mode):
        log["t"].append(arm.t)
        log["q"].append(arm.q)
        log["dq"].append(arm.dq)
        log["torque"].append(np.full(len(arm.q), np.nan) if arm.torque is None else arm.torque)
        log["gripper_pos"].append(arm.gripper_pos)
        log["action"].append(np.asarray(a, float))
        log["tcp_pos"].append(state["tcp_pos"])
        log["target_lead"].append(state["target_lead"])
        log["handle_pos"].append(state["handle_pos"])
        log["drawer_axis"].append(state["drawer_axis"])
        log["drawer_opening"].append(state["drawer_opening"])
        log["drawer_valid"].append(bool(drawer is not None and drawer.valid))
        log["verdict"].append(verdict.level)
        log["mode"].append(mode)
        log["torque_frac"].append(self.safety.max_torque_frac)
        log["tcp_speed"].append(self.safety.tcp_speed)
        log["agent_status"].append(self.agent.status())
        log["drawer_age"].append(float(drawer.age_s) if drawer is not None else np.nan)
        log["drawer_predicted"].append(float(getattr(drawer, "predicted_s", 0.0)) if drawer is not None else np.nan)
        g = getattr(drawer, "gripper", None) if drawer is not None else None     # estimator scene_model_gripper
        log["gripper_corr"].append(float(g["correction_axis_m"]) if g else np.nan)
        log["gripper_used"].append(bool(g and g.get("used_now")))
        caps = getattr(self.twin, "last_caps", None) or {}
        log["guard_engaged"].append(bool(caps.get("engaged", False)))
        log["approach_cap"].append(np.nan if caps.get("approach_cap") is None else float(caps["approach_cap"]))
        log["pull_cap"].append(np.nan if caps.get("pull_cap") is None else float(caps["pull_cap"]))
        log["guard_reflex"].append(bool(caps.get("reflex", False)))

    def _save(self, log, result) -> Path:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stem = self.log_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{self.agent.name}_{self.stage}_{result['outcome']}"
        arrays = {k: np.asarray(v) for k, v in log.items()}
        np.savez_compressed(str(stem) + ".npz", **arrays)
        meta = {**{k: v for k, v in result.items() if k != "log"}, "dt": self.backend.dt,
                "backend": type(self.backend).__name__, "env_cfg": self.twin.cfg, "deploy_cfg": self.cfg}
        with open(str(stem) + ".json", "w") as f:
            json.dump(meta, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        return Path(str(stem) + ".npz")


class _NoDrawer:
    """Stand-in so the start-pose check can run when no drawer is needed (probe stage)."""
    valid, opening_valid, messages, T_base_cabinet = False, False, ["not needed"], None
    drawer_opening = 0.0
