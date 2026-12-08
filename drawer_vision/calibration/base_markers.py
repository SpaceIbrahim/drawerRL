"""Extrinsics from tags placed at MEASURED poses in the robot base frame.

All corners of all visible base tags are stacked into one PnP problem
(known 3-D points in the base frame <-> pixels), which is much better
conditioned than using any single tag.  Accuracy is limited by how well the
tags' positions on the table were measured (~2-5 mm with a tape measure and
a square).  Tip: print the tags large (10-15 cm) and spread them out.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..camera.intrinsics import CameraIntrinsics
from ..geometry import Transform, rotation_angle_deg
from ..markers.detector import TagDetection
from ..markers.layout import MarkerLayout


def base_marker_correspondences(dets: list[TagDetection], layout: MarkerLayout):
    base = {b.id: b for b in layout.base}
    obj, img, used = [], [], []
    for d in dets:
        if d.id in base and (d.valid or d.reject_reason.startswith("pose ambiguous")):
            b = base[d.id]
            obj.append(b.T_parent_tag @ b.object_points())   # corners in base frame
            img.append(d.corners)
            used.append(d.id)
    if not obj:
        return None, None, []
    return np.vstack(obj), np.vstack(img), used


def T_base_cam_from_base_markers(dets: list[TagDetection], layout: MarkerLayout, intr: CameraIntrinsics,
                                 T_init: Transform | None = None):
    """Returns (T_base_cam, rms_px, used_ids) or (None, inf, [])."""
    obj, img, used = base_marker_correspondences(dets, layout)
    if obj is None:
        return None, np.inf, []
    if len(used) == 1:
        # single tag: planar 4-point problem, use IPPE in the tag's own z = 0 plane and move to the base frame.
        # If T_init is given, use it to disambiguate IPPE's two planar mirror solutions (avoids 60-130 deg flips).
        b = {m.id: m for m in layout.base}[used[0]]
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(b.object_points(), img, intr.K, intr.dist,
                                                    flags=cv2.SOLVEPNP_IPPE)
        if n == 0 or len(rvecs) == 0:
            return None, np.inf, []
        err_arr = np.asarray(errs, float).reshape(-1)
        cands = [(float(err_arr[i]), Transform.from_rvec_tvec(rvecs[i], tvecs[i]) @ b.T_parent_tag.inv())
                 for i in range(len(rvecs))]
        cands.sort(key=lambda x: x[0])
        T_cam_base0 = cands[0][1]
        if T_init is not None and len(cands) > 1:
            R_ref = T_init.inv().R
            d0 = rotation_angle_deg(cands[0][1].R, R_ref)
            d1 = rotation_angle_deg(cands[1][1].R, R_ref)
            # Pick the solution agreeing with T_init when the reprojection errors are close or the flip is large.
            if d1 < d0 and (cands[1][0] <= 2.5 * max(cands[0][0], 1e-6) or d0 > 25.0):
                T_cam_base0 = cands[1][1]
        rvec, tvec = (np.asarray(x, float).reshape(3, 1) for x in T_cam_base0.rvec_tvec())
    elif T_init is not None:
        r0, t0 = T_init.inv().rvec_tvec()
        ok, rvec, tvec = cv2.solvePnP(obj, img, intr.K, intr.dist, r0.reshape(3, 1), t0.reshape(3, 1),
                                      useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None, np.inf, []
    else:
        ok, rvec, tvec = cv2.solvePnP(obj, img, intr.K, intr.dist, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None, np.inf, []
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, intr.K, intr.dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, intr.K, intr.dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    T_cam_base = Transform.from_rvec_tvec(rvec, tvec)
    return T_cam_base.inv(), rms, used


def handle_shift_from_base_tags(T_cal: Transform, T_lives: list[Transform], handle: np.ndarray,
                                axis: np.ndarray) -> dict | None:
    """What a disagreement between the calibration and the base tags (tag 10) means AT THE HANDLE.

    The camera sees the handle once; placing that view with the tag-10 camera pose instead of the calibrated one moves
    it by ``shift``.  A camera-pose difference of a few mm / a few degrees can move a point 1 m away by centimetres
    (2026-12-01: 13.6 mm / 2.95 deg), and a rotation about the vertical leaves the cabinet's height right while moving
    it toward or away from the robot -- the error the push guard cares about.  ``axis``: the drawer's opening
    direction (toward the robot).  Median over ``T_lives`` (one tag-10 camera pose per frame).  Either the
    calibration or tag 10 (its taped position / twist on the table) is off; a tape measurement of the handle decides.
    """
    T_lives = [T for T in T_lives if T is not None]
    if not T_lives:
        return None
    h = np.asarray(handle, float)
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    side = np.cross([0.0, 0.0, 1.0], a)
    side = side / max(np.linalg.norm(side), 1e-9)
    h_cam = T_cal.inv() @ Transform(np.eye(3), h)
    shifts = np.array([(T @ h_cam).t - h for T in T_lives])
    s = np.median(shifts, axis=0)
    i_med = int(np.argmin(np.linalg.norm(shifts - s, axis=1)))
    T_med = T_lives[i_med]
    h10 = h + s
    return {"n": len(T_lives),
            "cam_diff_mm": float(np.linalg.norm(T_med.t - T_cal.t) * 1000),
            "cam_diff_deg": float(rotation_angle_deg(T_med.R, T_cal.R)),
            "along_mm": float(s @ a * 1000),           # + = tag 10 puts the handle closer to the robot
            "side_mm": float(s @ side * 1000),
            "vert_mm": float(s[2] * 1000),
            "r_cal_cm": float(np.hypot(*h[:2]) * 100),
            "r_tag10_cm": float(np.hypot(*h10[:2]) * 100)}


def describe_handle_shift(c: dict | None, ok_mm: float = 8.0, bad_mm: float = 15.0) -> tuple[str, str]:
    """(status 'OK' | 'WARN' | 'FAIL', plain-language message) for ``handle_shift_from_base_tags``."""
    if c is None:
        return "WARN", ("tag 10 not visible: no independent check of the calibration at the drawer. Tape-measure the "
                        "handle instead (base centre to the middle of the bar, horizontally)")
    big = max(abs(c["along_mm"]), abs(c["side_mm"]), abs(c["vert_mm"]))
    where = "closer to" if c["along_mm"] > 0 else "farther from"
    msg = (f"tag 10 and the hand-eye calibration disagree by {c['cam_diff_mm']:.1f} mm / {c['cam_diff_deg']:.2f} deg "
           f"on the camera pose. At the handle that is {abs(c['along_mm']):.0f} mm along the drawer axis (tag 10 puts "
           f"the handle {where} the robot), {abs(c['side_mm']):.0f} mm sideways, {abs(c['vert_mm']):.0f} mm up/down. "
           f"Handle distance: hand-eye {c['r_cal_cm']:.1f} cm, tag 10 {c['r_tag10_cm']:.1f} cm")
    if big <= ok_mm:
        return "OK", msg + " -- they agree"
    advice = (f". One of them is wrong. TAPE-MEASURE the handle (base centre to the middle of the bar, horizontally): "
              f"{c['r_cal_cm']:.1f} cm = the calibration is right (check tag 10's position, 35.5 cm straight ahead, and "
              f"that it isn't twisted); {c['r_tag10_cm']:.1f} cm = redo the hand-eye calibration")
    if abs(c["along_mm"]) > ok_mm:
        advice += (f" (with this calibration the push guard would stop {abs(c['along_mm']):.0f} mm "
                   + ("too deep: the fingers can hit the drawer face)" if c["along_mm"] > 0 else "too early)"))
    return ("FAIL" if big > bad_mm else "WARN"), msg + advice
