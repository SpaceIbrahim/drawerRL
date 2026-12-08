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
from ..geometry import Transform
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
        # single tag: planar 4-point problem, use IPPE and pick the lower-error solution.  IPPE needs the points in
        # the z = 0 plane, so solve in the tag's own frame and move the result to the base frame (a tag lying on
        # the table is at z = -robot_mount_height in the base frame; solving there directly gave 65 px errors).
        b = {m.id: m for m in layout.base}[used[0]]
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(b.object_points(), img, intr.K, intr.dist,
                                                    flags=cv2.SOLVEPNP_IPPE)
        k = int(np.argmin(np.asarray(errs).reshape(-1)))
        T_cam_base0 = Transform.from_rvec_tvec(rvecs[k], tvecs[k]) @ b.T_parent_tag.inv()
        rvec, tvec = (np.asarray(x, float).reshape(3, 1) for x in T_cam_base0.rvec_tvec())
    elif T_init is not None:
        r0, t0 = T_init.inv().rvec_tvec()
        _, rvec, tvec = cv2.solvePnP(obj, img, intr.K, intr.dist, r0.reshape(3, 1), t0.reshape(3, 1),
                                     useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    else:
        _, rvec, tvec = cv2.solvePnP(obj, img, intr.K, intr.dist, flags=cv2.SOLVEPNP_SQPNP)
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, intr.K, intr.dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, intr.K, intr.dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    T_cam_base = Transform.from_rvec_tvec(rvec, tvec)
    return T_cam_base.inv(), rms, used
