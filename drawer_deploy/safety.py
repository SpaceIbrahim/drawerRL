"""Safety monitor for the deploy loop.

Every control period it looks at the measured arm state and the vision state and returns a
verdict: OK, RELAX (stop pushing), HOLD (stand still this period) or ABORT (stop the robot).
It is independent of the policy -- it also guards the scripted fallback and the probe.

This is software supervision only.  It does NOT replace the physical e-stop, which must be
within reach whenever the real arm is powered.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .backends.base import ArmState

OK, RELAX, HOLD, ABORT = "ok", "relax", "hold", "abort"
_RANK = {OK: 0, RELAX: 1, HOLD: 2, ABORT: 3}


@dataclass
class Verdict:
    level: str = OK
    reasons: list = field(default_factory=list)

    def raise_to(self, level: str, reason: str) -> None:
        if _RANK[level] > _RANK[self.level]:
            self.level = level
        self.reasons.append(f"{level}: {reason}")


class SafetyMonitor:
    def __init__(self, cfg: dict, twin, torque_limits=None):
        self.c = cfg
        self.twin = twin
        lim = cfg.get("torque_limits") or torque_limits
        self.torque_limits = None if lim is None else np.asarray(lim, float)
        self.reset()

    def reset(self) -> None:
        self._t0 = None
        self._prev_tcp = None
        self._prev_t = None
        self._torque_high_since = None
        self._vision_bad_since = None
        self._prev_handle = None
        self.max_torque_frac = 0.0
        self.tcp_speed = 0.0
        self.last_handle_jump = False

    def assess(self, arm: ArmState, drawer, drawer_needed: bool = True, check_timeout: bool = True) -> Verdict:
        """``drawer``: the vision DrawerState; ``drawer_needed``: False while finishing / probing;
        ``check_timeout``: False while finishing (release / retreat have their own grace window)."""
        c, v, t = self.c, Verdict(), arm.t
        self.last_handle_jump = False
        self._t0 = t if self._t0 is None else self._t0
        if not (np.all(np.isfinite(arm.q)) and np.all(np.isfinite(arm.dq))):
            v.raise_to(ABORT, "non-finite joint feedback")
            return v
        tcp = self.twin.tcp_pos()

        # --- arm geometry / motion
        margin = self.twin.joint_margin_deg()
        if margin < c["joint_margin_stop_deg"]:
            v.raise_to(ABORT, f"joint within {margin:.1f} deg of its limit")
        # the controller's workspace box (v9: in the task frame, turned toward the drawer) + margin
        if not self.twin.controller.in_workspace(tcp, c["workspace_margin"]):
            v.raise_to(ABORT, f"TCP {np.round(tcp, 3).tolist()} outside the workspace box")
        if self._prev_tcp is not None and t > self._prev_t:
            self.tcp_speed = float(np.linalg.norm(tcp - self._prev_tcp) / (t - self._prev_t))
            if self.tcp_speed > c["max_tcp_speed"]:
                v.raise_to(ABORT, f"TCP moving at {self.tcp_speed:.2f} m/s")
        self._prev_tcp, self._prev_t = tcp, t

        # --- joint torques: back off before the arm's own protection trips
        self.max_torque_frac = 0.0
        if c.get("use_torque", True) and arm.torque is not None and self.torque_limits is not None:
            frac = np.abs(arm.torque) / self.torque_limits
            self.max_torque_frac = float(np.max(frac))
            if self.max_torque_frac >= c["torque_abort_fraction"]:
                self._torque_high_since = t if self._torque_high_since is None else self._torque_high_since
                if t - self._torque_high_since >= c["torque_abort_s"]:
                    v.raise_to(ABORT, f"joint {int(np.argmax(frac)) + 1} at its torque limit for "
                                      f"{c['torque_abort_s']:.1f} s")
            else:
                self._torque_high_since = None
            if self.max_torque_frac >= c["torque_relax_fraction"]:
                v.raise_to(RELAX, f"joint {int(np.argmax(frac)) + 1} at {self.max_torque_frac * 100:.0f}% torque")

        # --- vision
        if drawer_needed:
            bad = drawer is None or not drawer.valid or not drawer.opening_valid \
                or not np.all(np.isfinite(drawer.handle_pos)) \
                or not np.all(np.isfinite(drawer.drawer_axis)) \
                or not np.isfinite(drawer.drawer_opening)
            if not bad and self._prev_handle is not None and \
                    np.linalg.norm(drawer.handle_pos - self._prev_handle) > c["handle_jump_m"]:
                bad = True
                self.last_handle_jump = True
                v.raise_to(HOLD, "handle estimate jumped")
            elif bad:
                v.raise_to(HOLD, "drawer not seen: " + ("; ".join(drawer.messages) if drawer is not None else "no data"))
            if bad:
                self._vision_bad_since = t if self._vision_bad_since is None else self._vision_bad_since
                if t - self._vision_bad_since >= c["vision_abort_s"]:
                    v.raise_to(ABORT, f"no valid drawer estimate for {c['vision_abort_s']:.1f} s")
            else:
                self._vision_bad_since = None
                self._prev_handle = drawer.handle_pos.copy()

        if check_timeout and t - self._t0 > c["max_duration_s"]:
            v.raise_to(ABORT, f"attempt longer than {c['max_duration_s']:.0f} s")
        return v


def preflight(cfg: dict, twin, arm: ArmState, drawer, placement_map=None, nominal_cabinet_x=None,
              yaw_nominal_deg: float = 0.0, nominal_cabinet_y=None, y_range=None) -> list[str]:
    """Checks before the first motion.  Returns a list of problems (empty = go).

    ``nominal_cabinet_y`` / ``y_range`` ([min, max] offset, m): the sideways band the policy was trained on.
    The placement map covers only distance and yaw.  v9 policies (twin.uses_task_frame): ``placement_map`` is the
    ArmMap, and the start pose is the training start pose turned toward the drawer (the twin's task frame)."""
    from drawer_rl.placement import ArmMap

    from .placement import placement_problems, start_pose_command
    problems = []
    q_start = twin.start_q(drawer) if getattr(twin, "uses_task_frame", False) else twin.q_start
    err = np.degrees(np.max(np.abs((arm.q - q_start + np.pi) % (2 * np.pi) - np.pi)))
    if err > cfg["start_pose_tol_deg"]:
        problems.append(f"arm is {err:.0f} deg from the start pose" +
                        (" for this drawer" if getattr(twin, "uses_task_frame", False) else "") +
                        (" (v9c: the pre-grasp pose in front of the measured handle)"
                         if getattr(twin, "uses_pregrasp", False) else "") +
                        f" (run: {start_pose_command(q_start)})")
    if drawer is None or not drawer.valid:
        problems.append("drawer not visible: " + ("; ".join(drawer.messages) if drawer is not None else "no data"))
        return problems
    if not drawer.opening_valid:
        problems.append("drawer opening unknown (run scripts/vision/setup_scene.py)")
    elif drawer.drawer_opening > cfg["max_initial_opening"]:
        problems.append(f"drawer already {drawer.drawer_opening * 100:.1f} cm open")
    if isinstance(placement_map, ArmMap):                  # v9: anywhere the arm can open it
        if cfg.get("require_safe_placement", True):
            problems += placement_problems(drawer, twin, placement_map)
        return problems
    if cfg.get("require_safe_placement", True) and placement_map is not None and drawer.T_base_cabinet is not None:
        T = drawer.T_base_cabinet
        off_x = float(T.t[0] - nominal_cabinet_x)
        yaw = float(np.degrees(np.arctan2(T.R[1, 0], T.R[0, 0]))) - yaw_nominal_deg
        if not placement_map.is_safe(off_x, yaw):
            problems.append(f"drawer placement ({off_x * 100:+.1f} cm, {yaw:+.1f} deg from nominal) is outside the "
                            "region the arm can open / the policy was trained on (docs/media/reachability_map.png)")
    if cfg.get("require_safe_placement", True) and y_range is not None and nominal_cabinet_y is not None \
            and drawer.T_base_cabinet is not None:
        off_y = float(drawer.T_base_cabinet.t[1] - nominal_cabinet_y)
        tol = cfg.get("y_tolerance_m", 0.005)
        if not (y_range[0] - tol <= off_y <= y_range[1] + tol):
            problems.append(f"drawer is {off_y * 100:+.1f} cm sideways from nominal; the policy was trained on "
                            f"{y_range[0] * 100:+.0f} .. {y_range[1] * 100:+.0f} cm (move it "
                            f"{'left' if off_y < 0 else 'right'}, as seen from the robot)")
    return problems
