"""v9 deploy helpers: the task frame and the placement check from the camera's cabinet estimate.

A v9 policy works in a frame turned toward the drawer's bearing (drawer_rl/placement.py).  Before the first motion the
deploy loop measures the cabinet, computes that bearing exactly as training did (the closed handle's bearing), checks the
placement against the arm map the policy was trained on, and needs the arm at the start pose turned to that bearing.
"""
from __future__ import annotations

import math

import numpy as np

from drawer_rl.placement import ArmMap, placement_from_cabinet


def closed_handle_from_drawer(drawer, twin) -> np.ndarray | None:
    """Closed handle-bar centre (base frame) from a DrawerState: from the cabinet pose if known (static, best), else
    from the current handle estimate moved back along the axis by the measured opening."""
    T = getattr(drawer, "T_base_cabinet", None)
    if T is not None:
        # the partner's twin (drawer_deploy/partner.py) names the cabinet-frame handle differently
        hl = getattr(twin, "cabinet_handle_local", None)
        return np.asarray(T @ (twin.env.handle_center_local if hl is None else hl), float)
    if drawer is not None and drawer.valid and np.all(np.isfinite(drawer.handle_pos)):
        op = float(drawer.drawer_opening) if drawer.opening_valid and np.isfinite(drawer.drawer_opening) else 0.0
        return np.asarray(drawer.handle_pos, float) - np.asarray(drawer.drawer_axis, float) * op
    return None


def task_yaw_from_drawer(drawer, twin) -> float | None:
    """Bearing (rad) of the closed handle: the task frame of a v9 policy.  None if the drawer is not seen."""
    h = closed_handle_from_drawer(drawer, twin)
    return None if h is None else float(math.atan2(h[1], h[0]))


def measured_placement(drawer, env_cfg) -> dict | None:
    """(theta_deg, r, delta_deg, dz) of the measured cabinet (None without a cabinet pose)."""
    T = getattr(drawer, "T_base_cabinet", None)
    if T is None:
        return None
    yaw = math.degrees(math.atan2(T.R[1, 0], T.R[0, 0]))
    return placement_from_cabinet(T.t, yaw, env_cfg["drawer"], env_cfg["scene"])


def placement_problems(drawer, twin, arm_map: ArmMap, joint1_margin_deg: float = 5.0) -> list[str]:
    """Is the measured drawer placement one the arm can open and the policy was trained on?"""
    p = measured_placement(drawer, twin.cfg)
    if p is None:
        return ["no cabinet pose (run scripts/vision/setup_scene.py to record the drawer)"]
    out = []
    pc = twin.cfg["task"]["randomization"].get("placement", {})
    desc = (f"handle {p['r'] * 100:.1f} cm from the base at bearing {p['theta_deg']:+.0f} deg, drawer turned "
            f"{p['delta_deg']:+.1f} deg from facing the robot, cabinet {p['dz'] * 100:+.1f} cm from the table")
    ranges = {"r": pc.get("r"), "delta_deg": pc.get("delta_deg"), "dz": pc.get("dz")}
    for k, rng in ranges.items():
        if rng is not None and not (rng[0] - 1e-6 <= p[k] <= rng[1] + 1e-6):
            out.append(f"{desc}: {k} outside the trained range {rng}")
    if not out and not arm_map.is_safe(p["r"], p["delta_deg"], p["dz"]):
        out.append(f"{desc}: outside the region the arm can open with margin (generated/arm_map.png). "
                   "Turn the drawer counter-clockwise (seen from above) or move it farther away -- see "
                   "generated/table_guide.png (both drawn by scripts/build_placement_map.py)")
    if not out:
        q1a, q1b = arm_map.q1_range(p["r"], p["delta_deg"], p["dz"])
        th = math.radians(p["theta_deg"])
        lo, hi = twin.q_limits[0]
        m = math.radians(joint1_margin_deg)
        if q1a + th < lo + m or q1b + th > hi - m:
            out.append(f"{desc}: joint 1 would come within {joint1_margin_deg:.0f} deg of its limit (bearing too far "
                       "round to the side)")
    return out


def load_placement_map(env_cfg: dict):
    """The map the deploy preflight checks the drawer against: the ArmMap of a v9 policy, the distance x yaw
    PlacementMap of a v6-v8 policy, or None."""
    r = env_cfg["task"]["randomization"]
    pc = r.get("placement") or {}
    if pc.get("mode") == "table" and pc.get("arm_map"):
        return ArmMap.load(pc["arm_map"], pc.get("erode"), pc.get("min_joint_margin_deg"))
    if r.get("placement_map"):
        from drawer_rl.placement_map import PlacementMap
        return PlacementMap.load(r["placement_map"], r.get("placement_map_erode"))
    return None


def start_pose_command(q_start: np.ndarray) -> str:
    """The lab-tested way to move the real arm to a joint pose (Kortex planner, path checked in sim first)."""
    deg = " ".join(f"{v:.1f}" for v in np.degrees((np.asarray(q_start) + np.pi) % (2 * np.pi) - np.pi))
    return f"python -m sim2real.mirror goto --deg {deg}"
