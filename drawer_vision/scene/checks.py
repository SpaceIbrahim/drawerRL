"""Scene-setup health checks.  Each returns a CheckResult (ok / warn / fail + advice)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..calibration.base_markers import T_base_cam_from_base_markers
from ..calibration.storage import ExtrinsicsResult
from ..geometry import Transform, rotation_angle_deg
from ..markers.detector import TagDetection
from ..markers.layout import MarkerLayout
from .reference import nominal_sim_cabinet, nominal_sim_handle

OK, WARN, FAIL = "OK", "WARN", "FAIL"


@dataclass
class CheckResult:
    name: str
    status: str
    message: str

    def __str__(self):
        return f"[{self.status:4s}] {self.name}: {self.message}"


def check_intrinsics(intr) -> CheckResult:
    if intr is None:
        return CheckResult("intrinsics", FAIL, "camera has no intrinsics (calibrate or use the ZED SDK)")
    fov = math.degrees(2 * math.atan(intr.height / 2 / intr.fy))
    return CheckResult("intrinsics", OK, f"{intr.width}x{intr.height}, fx={intr.fx:.1f}, vFOV={fov:.1f} deg, "
                                         f"source={intr.source}")


def check_tag_visibility(dets: list[TagDetection], layout: MarkerLayout, frames_seen: dict[int, int],
                         n_frames: int) -> list[CheckResult]:
    out = []
    by_id = {d.id: d for d in dets}
    wanted = [(d, True) for d in layout.drawer_tags]
    for c in layout.cabinet_tags or ([layout.cabinet] if layout.cabinet else []):
        wanted.append((c, True))
    wanted += [(b, False) for b in layout.base]
    for spec, required in wanted:
        seen = frames_seen.get(spec.id, 0) / max(n_frames, 1)
        d = by_id.get(spec.id)
        if d is None:
            st = FAIL if required else WARN
            out.append(CheckResult(f"tag {spec.name} (id {spec.id})", st,
                                   f"not visible (seen in {seen:.0%} of frames)" +
                                   (" -- point the camera at it / check lighting & glare" if required else "")))
            continue
        advice = []
        if d.view_angle_deg > 55:
            advice.append(f"tag viewed at {d.view_angle_deg:.0f} deg: move the camera more in front of it")
        if d.side_px < 40:
            advice.append(f"tag only {d.side_px:.0f}px wide: move the camera closer / print it bigger / raise resolution")
        if seen < 0.9:
            advice.append(f"detected in only {seen:.0%} of frames (flicker)")
        st = FAIL if not d.valid else (WARN if advice else OK)
        msg = (f"dist {d.distance_m:.2f} m, angle {d.view_angle_deg:.0f} deg, {d.side_px:.0f}px, "
               f"reproj {d.reproj_px:.2f}px, seen {seen:.0%}")
        if not d.valid:
            msg += f" REJECTED: {d.reject_reason}"
        out.append(CheckResult(f"tag {spec.name} (id {spec.id})", st, msg + ("; " + "; ".join(advice) if advice else "")))
    return out


def check_extrinsics(ext: ExtrinsicsResult | None, dets, layout: MarkerLayout, intr,
                     max_age_h: float = 24 * 7) -> list[CheckResult]:
    if ext is None:
        return [CheckResult("extrinsics", FAIL, "no calibration file -- run calibrate_extrinsics.py")]
    out = []
    msg = f"method={ext.method}, created {ext.created}"
    if ext.residual_mm is not None:
        msg += f", residual {ext.residual_mm:.1f} mm"
    st = OK
    if ext.residual_mm is not None and ext.residual_mm > 8:
        st, msg = WARN, msg + " (high: redo calibration with more / better spread samples)"
    if ext.age_hours() > max_age_h:
        st, msg = WARN, msg + f" (older than {max_age_h / 24:.0f} days)"
    out.append(CheckResult("extrinsics", st, msg))
    if layout.base:
        T_live, rms, used = T_base_cam_from_base_markers(dets, layout, intr, ext.T_base_cam)
        if T_live is not None:
            dmm = np.linalg.norm(T_live.t - ext.T_base_cam.t) * 1000
            ddeg = rotation_angle_deg(T_live.R, ext.T_base_cam.R)
            st = OK if dmm < 10 and ddeg < 1.5 else WARN
            out.append(CheckResult("extrinsics vs base tags", st,
                                   f"live estimate differs by {dmm:.1f} mm / {ddeg:.2f} deg (tags {used})" +
                                   ("" if st == OK else " -- camera moved, tag 10 moved, or the calibration is off: "
                                    "step [6] says what this means at the handle and how to tell which")))
    return out


def check_camera_geometry(T_base_cam: Transform, handle_base: np.ndarray, axis_base: np.ndarray) -> list[CheckResult]:
    out = []
    cam = T_base_cam.t
    to_cam = cam - handle_base
    dist = np.linalg.norm(to_cam)
    # angle between the drawer front normal (= open axis) and the line of sight
    ang = math.degrees(math.acos(np.clip(axis_base @ to_cam / dist, -1, 1)))
    st = OK if ang < 60 else WARN
    out.append(CheckResult("camera vs drawer front", st,
                           f"camera {dist:.2f} m from the handle, {ang:.0f} deg off the drawer normal" +
                           ("" if st == OK else " -- tag will be foreshortened, move the camera more in front")))
    # occlusion heuristic: the robot works between its base and the handle
    seg = handle_base - np.zeros(3)
    seg_dir = seg / np.linalg.norm(seg)
    ray = to_cam / dist
    behind_robot = (cam @ seg_dir) < 0.2 and abs(np.cross(seg_dir, cam)[2]) < 0.25
    if behind_robot or ray @ (-seg_dir) > 0.85:
        out.append(CheckResult("occlusion", WARN, "camera looks along the robot's reach direction -- the arm will "
                                                  "likely hide the drawer tag while grasping. Place the camera to the "
                                                  "side (45-70 deg) or add a second drawer tag."))
    else:
        out.append(CheckResult("occlusion", OK, "camera is off to the side of the robot's reach path"))
    if cam[2] < handle_base[2]:
        out.append(CheckResult("camera height", WARN, "camera is below the handle; a raised view (20-40 deg down) "
                                                      "is less likely to be blocked by the arm"))
    return out


def check_against_training(T_base_cab: Transform, handle_base: np.ndarray, env_cfg: dict) -> list[CheckResult]:
    """Is the real drawer inside what the policy saw during training?"""
    r = env_cfg["task"]["randomization"]
    pc = r.get("placement") or {}
    if pc.get("mode") == "table" and pc.get("arm_map"):
        # v9: anywhere the arm can open it -> ask the arm map in the training parametrisation
        from drawer_rl.placement import ArmMap, placement_from_cabinet
        am = ArmMap.load(pc["arm_map"], pc.get("erode"), pc.get("min_joint_margin_deg"))
        yaw = math.degrees(math.atan2(T_base_cab.R[1, 0], T_base_cab.R[0, 0]))
        p = placement_from_cabinet(T_base_cab.t, yaw, env_cfg["drawer"], env_cfg["scene"])
        inside = all(pc[k][0] - 1e-6 <= p[k] <= pc[k][1] + 1e-6
                     for k in ("r", "delta_deg", "dz", "theta_deg") if pc.get(k))
        lat = pc.get("lateral_m")
        if lat is not None:
            inside = inside and abs(p["r"] * math.sin(math.radians(p["theta_deg"]))) <= float(lat) + 1e-6
        from drawer_deploy.placement import describe_placement, placement_advice
        ok, advice = placement_advice(p, pc, am)
        ok = ok and inside and am.is_safe(p["r"], p["delta_deg"], p["dz"])
        msg = describe_placement(p) + "".join("\n         -> " + a for a in advice)
        return [CheckResult("drawer vs training distribution", OK if ok else WARN, msg)]
    nom_cab, nom_h = nominal_sim_cabinet(env_cfg), nominal_sim_handle(env_cfg)
    d = handle_base - nom_h
    yaw_err = math.degrees(math.atan2(T_base_cab.R[1, 0], T_base_cab.R[0, 0])) - \
        math.degrees(math.atan2(nom_cab.R[1, 0], nom_cab.R[0, 0]))
    tol_xy = np.array(r["drawer_xy"]) + 0.01      # 1 cm grace even with no randomisation
    tol_z = r["drawer_z"] + 0.01
    tol_yaw = r["drawer_yaw_deg"] + 2.0
    ok = abs(d[0]) <= tol_xy[0] and abs(d[1]) <= tol_xy[1] and abs(d[2]) <= tol_z and abs(yaw_err) <= tol_yaw
    if r.get("placement_map"):
        # distance / rotation trained jointly from the reachability map: ask the map
        from drawer_rl.placement_map import PlacementMap
        pm = PlacementMap.load(r["placement_map"], r.get("placement_map_erode"))
        off_x = float(T_base_cab.t[0] - nom_cab.t[0])
        xr, yr = r.get("drawer_offset_x", [-tol_xy[0], tol_xy[0]]), r.get("drawer_yaw_range_deg", [-tol_yaw, tol_yaw])
        in_range = xr[0] - 0.01 <= off_x <= xr[1] + 0.01 and yr[0] - 2 <= yaw_err <= yr[1] + 2
        ok = in_range and pm.is_safe(off_x, yaw_err) and abs(d[1]) <= tol_xy[1] and abs(d[2]) <= tol_z
        tol_xy = np.array([max(abs(xr[0]), abs(xr[1])), tol_xy[1]])
        tol_yaw = max(abs(yr[0]), abs(yr[1]))
    msg = (f"handle offset from training pose: dx={d[0] * 100:+.1f} dy={d[1] * 100:+.1f} dz={d[2] * 100:+.1f} cm, "
           f"yaw {yaw_err:+.1f} deg (allowed +/-{tol_xy[0] * 100:.1f}/{tol_xy[1] * 100:.1f}/{tol_z * 100:.1f} cm, "
           f"+/-{tol_yaw:.1f} deg)")
    if not ok:
        msg += (" -- outside what the policy was trained on (or a placement the arm cannot open, see "
                "docs/media/reachability_map.png): move / turn the drawer back towards the nominal pose")
    return [CheckResult("drawer vs training distribution", OK if ok else WARN, msg)]
