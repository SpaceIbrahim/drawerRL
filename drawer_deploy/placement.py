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


def _turn_words(d_deg: float) -> str:
    return f"{abs(d_deg):.0f} deg {'counter-clockwise' if d_deg > 0 else 'clockwise'} (seen from above)"


def describe_placement(p: dict) -> str:
    side = "straight ahead" if abs(p["theta_deg"]) < 0.5 else \
        f"{abs(p['theta_deg']):.0f} deg to the robot's {'left' if p['theta_deg'] > 0 else 'right'}"
    turn = "facing the robot" if abs(p["delta_deg"]) < 0.5 else \
        f"turned {abs(p['delta_deg']):.1f} deg {'counter-clockwise' if p['delta_deg'] > 0 else 'clockwise'} from facing the robot"
    return (f"handle {p['r'] * 100:.1f} cm from the base, {side}; drawer {turn}; cabinet {p['dz'] * 100:+.1f} cm "
            f"from the table")


def placement_advice(p: dict, pc: dict, arm_map: ArmMap | None, r_step: float = 0.0025, d_step: float = 0.5,
                     margin_r: float = 0.01, margin_deg: float = 3.0) -> tuple[bool, list[str]]:
    """Plain-language verdict on a measured placement ``p`` (theta_deg, r, delta_deg, dz): (ok, lines).

    Outside the trained range or the arm map: the smallest move (handle distance and turn, the bearing kept) that
    brings it back inside with ``margin_r`` / ``margin_deg`` to spare.  Inside: how far it can move each way before
    it is outside (a placement right at the edge can be refused by the run's pre-check after a little camera noise).
    Turning counter-clockwise seen from above = increasing delta (yaw about the base's z axis, which points up).
    """
    rng = {k: pc.get(k) for k in ("r", "delta_deg", "dz", "theta_deg")}
    lat = pc.get("lateral_m")
    lines = []

    def in_rng(k, v):
        return rng[k] is None or rng[k][0] - 1e-6 <= v <= rng[k][1] + 1e-6

    def ok_at(r, d):
        if not (in_rng("r", r) and in_rng("delta_deg", d)):
            return False
        if lat is not None and abs(r * math.sin(math.radians(p["theta_deg"]))) > float(lat) + 1e-6:
            return False
        return arm_map is None or arm_map.is_safe(r, d, p["dz"])

    fixed_ok = True
    if not in_rng("dz", p["dz"]):
        fixed_ok = False
        lo, hi = rng["dz"]
        off = p["dz"] - (hi if p["dz"] > hi else lo)
        lines.append(f"the cabinet measures {abs(off) * 100:.1f} cm too {'high' if off > 0 else 'low'} for training "
                     f"({lo * 100:+.0f} to {hi * 100:+.0f} cm from the table). It should stand flat on the table: if it "
                     "does, the camera calibration is off")
    if not in_rng("theta_deg", p["theta_deg"]):
        fixed_ok = False
        lo, hi = rng["theta_deg"]
        off = p["theta_deg"] - (hi if p["theta_deg"] > hi else lo)
        lines.append(f"the handle is {abs(off):.0f} deg too far to the robot's {'left' if off > 0 else 'right'} "
                     f"(trained {lo:+.0f} to {hi:+.0f} deg): move the cabinet toward straight ahead")
    if lat is not None:
        side_m = abs(p["r"] * math.sin(math.radians(p["theta_deg"])))
        if side_m > float(lat) + 1e-6:
            fixed_ok = False
            lines.append(f"the handle is {side_m * 100:.1f} cm to the side of straight ahead, {(side_m - float(lat)) * 100:.1f} "
                         f"cm more than trained (lateral_m {float(lat) * 100:.0f} cm): move the cabinet toward straight ahead")
    if not fixed_ok:              # height / bearing first: the arm map is only meaningful once those are right
        return False, lines
    r0, d0 = p["r"], p["delta_deg"]
    here = ok_at(r0, d0)
    if here:
        def reach(dr, dd, n_max):
            for k in range(1, n_max + 1):
                if not ok_at(r0 + k * dr, d0 + k * dd):
                    return (k - 1) * max(abs(dr), abs(dd))
            return None
        closer, farther = reach(-r_step, 0, 60), reach(r_step, 0, 60)
        cw, ccw = reach(0, -d_step, 80), reach(0, d_step, 80)
        fmt_r = lambda v: "15+ cm" if v is None else f"{v * 100:.1f} cm"
        fmt_d = lambda v: "40+ deg" if v is None else f"{v:.0f} deg"
        lines.append(f"margin before it leaves the safe region: {fmt_r(closer)} closer / {fmt_r(farther)} farther, "
                     f"{fmt_d(cw)} clockwise / {fmt_d(ccw)} counter-clockwise")
        tight = [(v, lim) for v, lim in ((closer, margin_r), (farther, margin_r), (cw, margin_deg), (ccw, margin_deg))
                 if v is not None and v < lim]
        if tight:
            mv = []
            if closer is not None and closer < margin_r:
                mv.append(f"slide it {(margin_r - closer + r_step) * 100:.1f} cm farther from the base")
            elif farther is not None and farther < margin_r:
                mv.append(f"slide it {(margin_r - farther + r_step) * 100:.1f} cm closer to the base")
            if cw is not None and cw < margin_deg:
                mv.append(f"turn it {margin_deg - cw + d_step:.0f} deg counter-clockwise")
            elif ccw is not None and ccw < margin_deg:
                mv.append(f"turn it {margin_deg - ccw + d_step:.0f} deg clockwise")
            lines.append("close to the edge (camera noise or a bump can make the run's pre-check refuse it); for more "
                         "margin " + " and ".join(mv))
        return fixed_ok, lines
    best = None
    for with_margin in (True, False):
        for i in range(-48, 49):
            for j in range(-80, 81):
                r, d = r0 + i * r_step, d0 + j * d_step
                if not ok_at(r, d):
                    continue
                if with_margin and not all(ok_at(r + a, d + b) for a, b in
                                           ((margin_r, 0), (-margin_r, 0), (0, margin_deg), (0, -margin_deg))):
                    continue
                cost = (i * r_step / 0.01) ** 2 + (j * d_step / 3.0) ** 2
                if best is None or cost < best[0]:
                    best = (cost, r, d)
        if best is not None:
            break
    if best is None:
        lines.append("OUTSIDE the safe region, and no spot within 12 cm / 40 deg at this bearing is safe: move the "
                     "cabinet toward straight ahead, handle about 62 cm out, facing the robot")
        return False, lines
    _, r1, d1 = best
    mv = []
    if abs(r1 - r0) >= r_step * 0.99:
        mv.append(f"slide the handle {abs(r1 - r0) * 100:.1f} cm {'farther from' if r1 > r0 else 'closer to'} the base "
                  f"({r0 * 100:.1f} -> {r1 * 100:.1f} cm)")
    if abs(d1 - d0) >= d_step * 0.99:
        mv.append(f"turn the drawer {_turn_words(d1 - d0)} ({d0:+.1f} -> {d1:+.1f} deg)")
    why = []
    if not in_rng("r", r0):
        why.append(f"distance outside the trained {rng['r'][0] * 100:.0f}-{rng['r'][1] * 100:.0f} cm")
    if not in_rng("delta_deg", d0):
        why.append(f"turn outside the trained {rng['delta_deg'][0]:+.0f} to {rng['delta_deg'][1]:+.0f} deg")
    if not why:
        why.append("the arm map says the arm can't open it there with margin")
    lines.append(f"OUTSIDE the safe region ({'; '.join(why)}). To fix: " + " and ".join(mv)
                 + ". Then rerun setup_scene.py")
    return False, lines


def placement_problems(drawer, twin, arm_map: ArmMap, joint1_margin_deg: float | None = None) -> list[str]:
    """Is the measured drawer placement one the arm can open and the policy was trained on?"""
    p = measured_placement(drawer, twin.cfg)
    if p is None:
        return ["no cabinet pose (run scripts/vision/setup_scene.py to record the drawer)"]
    out = []
    pc = twin.cfg["task"]["randomization"].get("placement", {})
    desc = describe_placement(p)
    ok, advice = placement_advice(p, pc, arm_map)
    if not ok:
        out.append(f"{desc}: " + "; ".join(advice))
    if not out:
        q1a, q1b = arm_map.q1_range(p["r"], p["delta_deg"], p["dz"])
        th = math.radians(p["theta_deg"])
        lo, hi = twin.q_limits[0]
        j1_margin = float(pc.get("joint1_margin_deg", 5.0)) if joint1_margin_deg is None else float(joint1_margin_deg)
        m = math.radians(j1_margin)
        if q1a + th < lo + m or q1b + th > hi - m:
            out.append(f"{desc}: joint 1 would come within {j1_margin:.0f} deg of its limit (bearing too far "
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
