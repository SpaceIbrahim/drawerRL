"""Depth-based refinement of tag poses (ZED depth map).

Monocular PnP is accurate laterally but its distance estimate degrades for
small / far / oblique tags.  We fit a plane to the depth points inside the
tag, then intersect the ray through the tag centre with that plane.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..camera.intrinsics import CameraIntrinsics
from ..geometry import Transform
from ..markers.detector import TagDetection


def tag_depth_points(det: TagDetection, depth: np.ndarray, intr: CameraIntrinsics, shrink: float = 0.7):
    c = det.corners
    center = c.mean(0)
    poly = (center + (c - center) * shrink).astype(np.int32)
    mask = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, poly, 1)
    v, u = np.nonzero(mask)
    z = depth[v, u]
    ok = np.isfinite(z) & (z > 0)
    u, v, z = u[ok], v[ok], z[ok]
    x = (u - intr.cx) / intr.fx * z
    y = (v - intr.cy) / intr.fy * z
    return np.column_stack([x, y, z])


def refine_with_depth(det: TagDetection, depth: np.ndarray, intr: CameraIntrinsics, shrink: float = 0.7,
                      min_points: int = 30, max_plane_rms: float = 0.004, max_correction: float = 0.05):
    """Returns True if the detection's translation was replaced by the depth estimate."""
    if det.T_cam_tag is None or depth is None:
        return False
    if intr.dist is not None and np.any(np.abs(intr.dist) > 1e-9):
        return False   # depth from the ZED SDK is aligned to the rectified image only
    P = tag_depth_points(det, depth, intr, shrink)
    if len(P) < min_points:
        det.extra["depth"] = f"only {len(P)} depth points"
        return False
    centroid = np.median(P, axis=0)
    _, s, Vt = np.linalg.svd(P - centroid, full_matrices=False)
    n = Vt[-1]
    rms = s[-1] / np.sqrt(len(P))
    if rms > max_plane_rms:
        det.extra["depth"] = f"plane rms {rms * 1000:.1f}mm"
        return False
    uv = det.center_px
    ray = np.array([(uv[0] - intr.cx) / intr.fx, (uv[1] - intr.cy) / intr.fy, 1.0])
    denom = n @ ray
    if abs(denom) < 1e-6:
        return False
    p = ray * (n @ centroid) / denom
    if np.linalg.norm(p - det.T_cam_tag.t) > max_correction:
        det.extra["depth"] = "depth disagrees with PnP"
        return False
    det.extra["depth_correction_m"] = float(np.linalg.norm(p - det.T_cam_tag.t))
    det.T_cam_tag = Transform(det.T_cam_tag.R, p)
    det.depth_refined = True
    return True
