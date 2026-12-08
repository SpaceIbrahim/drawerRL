"""Where the robot arm is in the image, so its pixels can be left out of the drawer estimate.

Audit H4 (2026-11-23): once the gripper and forearm cover most of the drawer front, the depth-based opening read the
ARM instead of the drawer, and the filter locked onto it.  The deploy loop knows exactly where the arm is (the
kinematic twin, driven by the measured joint angles), so it hands the vision pipeline one oriented box per arm link
(robot base frame); the pipeline projects them into the image and masks those pixels out of the depth fit and out of
the tag fit (a finger over a tag corner moves that corner).

    boxes = arm_boxes(env)                              # list of (8, 3) corner arrays, robot base frame
    mask  = occlusion_mask(boxes, T_base_cam, intr, (H, W), dilate_px=8)
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np

_SIGNS = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))       # (8, 3)


def arm_geom_ids(env) -> list[int]:
    """Visual geoms (no collision) of every body under the robot base, incl. the fingers."""
    m = env.model
    bodies = set(env._subtree(env.base_body))
    ids = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0]
    if not ids:                                     # a model without separate visual geoms: take them all
        ids = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies]
    return ids


def arm_boxes(env, inflate_m: float = 0.01, geom_ids=None, data=None) -> list[np.ndarray]:
    """One oriented bounding box (8 corners, robot base frame) per arm geom, grown by ``inflate_m``."""
    m = env.model
    d = env.data if data is None else data
    gids = arm_geom_ids(env) if geom_ids is None else geom_ids
    R_bw = env.base_R.T
    p_w = env.base_pos
    out = []
    for g in gids:
        aabb = m.geom_aabb[g]
        local = aabb[:3] + _SIGNS * (aabb[3:] + inflate_m)
        world = d.geom_xpos[g] + local @ d.geom_xmat[g].reshape(3, 3).T
        out.append((world - p_w) @ R_bw.T)
    return out


def occlusion_mask(boxes, T_base_cam, intr, shape, dilate_px: int = 8) -> np.ndarray | None:
    """uint8 mask (255 = arm) of the projected boxes, or None if there are none in front of the camera."""
    if not boxes:
        return None
    H, W = shape[:2]
    mask = np.zeros((H, W), np.uint8)
    T_cam_base = T_base_cam.inv()
    K, dist = intr.K, intr.dist
    any_drawn = False
    for B in boxes:
        P = T_cam_base @ np.asarray(B, float)
        P = P[P[:, 2] > 0.05]
        if len(P) < 3:
            continue
        if dist is not None and np.any(np.abs(dist) > 1e-12):
            uv, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), K, dist)
            uv = uv.reshape(-1, 2)
        else:
            uv = np.column_stack([K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2], K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]])
        if np.all((uv[:, 0] < 0) | (uv[:, 0] >= W) | (uv[:, 1] < 0) | (uv[:, 1] >= H)) and \
                (uv[:, 0].max() < 0 or uv[:, 0].min() >= W or uv[:, 1].max() < 0 or uv[:, 1].min() >= H):
            continue
        hull = cv2.convexHull(np.clip(uv, -4 * W, 4 * W).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(mask, hull, 255)
        any_drawn = True
    if not any_drawn:
        return None
    if dilate_px > 0:
        k = 2 * int(dilate_px) + 1
        mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
    return mask


def corners_masked(corners: np.ndarray, mask: np.ndarray | None) -> bool:
    """True if any of a tag's pixel corners lies on the arm mask."""
    if mask is None:
        return False
    H, W = mask.shape
    for u, v in np.round(np.asarray(corners)).astype(int):
        if 0 <= u < W and 0 <= v < H and mask[v, u]:
            return True
    return False
